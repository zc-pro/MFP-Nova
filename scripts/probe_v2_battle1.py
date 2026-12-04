"""Battle 1 (Zero-Retrain Val-Only 5-Fold OOF Falsification Probe) on v2_final_3seed_cos65.

Tests strictly on Val (zero Test access, zero per-class Val bias):
1. 3-Seed Ensemble Val OOF StructEJ for fine39 (v2) and major15 (v2);
2. Count-shrunk PMI-Atom-EJ (stripping marginal priors via Empirical-Bayes shrunk PMI, tau=20);
3. Low-DOF major15 3-Seed residual axis-disagreement gating on fine39 (1 global scalar);
4. Dual-track reporting: Full Val (8,529) AND Val excluding giant Val cluster_id=1272.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mfp_nova.bio_taxonomy import granularity_mutex_matrix, partial_label_bio_eval
from mfp_nova.data import PeptideData
from mfp_nova.decisions import compute_train_pair_coupling, expected_jaccard_decode
from mfp_nova.multimodal import function_projection, label_statistics
from probe_stage2b_offline import cluster_folds, fit_prior_aware_bce, logit, sample_jaccard, sigmoid
from probe_stage5_b0 import eval_5fold_b0, fit_pair_and_card_grid


def build_shrunk_pmi_table(y_train, mutex_matrix=None, tau=20.0, clip=6.0):
    """Compute Empirical-Bayes shrunk higher-order PMI(S) strictly from Train targets (|S| >= 2)."""
    y = np.asarray(y_train, dtype=bool)
    n, c = y.shape
    pos = y.sum(axis=0).astype(np.float64)
    p_marg = (pos + 0.5) / (n + 1.0)
    log_p = np.log(p_marg)
    log_1mp = np.log(1.0 - p_marg)
    base_log_empty = float(log_1mp.sum())

    mutex = np.asarray(mutex_matrix, dtype=bool) if mutex_matrix is not None else None
    counts = Counter(tuple(np.flatnonzero(row).tolist()) for row in y)
    pmi_table = {}
    for atom, cnt in counts.items():
        if len(atom) < 2:
            continue
        if mutex is not None:
            illegal = False
            for i in range(len(atom)):
                for j in range(i + 1, len(atom)):
                    if mutex[atom[i], atom[j]]:
                        illegal = True
                        break
                if illegal:
                    break
            if illegal:
                continue
        log_emp = np.log(cnt / float(n))
        log_ind = base_log_empty + sum(log_p[k] - log_1mp[k] for k in atom)
        raw_pmi = float(np.clip(log_emp - log_ind, -float(clip), float(clip)))
        shrink = float(cnt) / (float(cnt) + float(tau))
        pmi_table[atom] = np.float32(shrink * raw_pmi)
    return pmi_table


def pmi_atom_ej_decode(probabilities, top_m=8, mutex_matrix=None, pair_matrix=None,
                       pair_weight=0.0, card_bias=0.0, pmi_table=None, pmi_weight=0.0):
    """Expected Jaccard over top-M legal states with shrunk higher-order PMI(S) energy."""
    if not pmi_table or float(pmi_weight) == 0.0:
        return expected_jaccard_decode(
            probabilities, top_m=top_m, mutex_matrix=mutex_matrix,
            pair_matrix=pair_matrix, pair_weight=pair_weight, card_bias=card_bias,
        )
    probs = np.asarray(probabilities, dtype=np.float64)
    n, c = probs.shape
    m = min(int(top_m), c)
    order = np.argsort(-probs, axis=1)
    top_idx = order[:, :m]
    p_top = np.take_along_axis(probs, top_idx, axis=1)

    states = np.array([[(s >> j) & 1 for j in range(m)] for s in range(1 << m)], dtype=np.float32)
    cand_s = states[1:]
    state_sizes = states.sum(axis=1)
    inter = states @ cand_s.T
    union_base = state_sizes[:, None] + cand_s.sum(axis=1, keepdims=True).T - inter
    j_mat = np.where(union_base > 0, inter / np.maximum(union_base, 1.0), 0.0).astype(np.float32)

    mutex = np.asarray(mutex_matrix, dtype=bool) if mutex_matrix is not None else None
    pair_mat = np.asarray(pair_matrix, dtype=np.float32) if pair_matrix is not None else None
    use_pair = pair_mat is not None and float(pair_weight) != 0.0
    pair_in_s = np.triu(states[:, :, None] * states[:, None, :], k=1) if (mutex is not None or use_pair) else None
    pair_in_c = pair_in_s[1:] if pair_in_s is not None else None

    # Pre-index which bit positions belong to each multi-label state (|S| >= 2).
    multi_state_bits = [(s, [j for j in range(m) if (s >> j) & 1]) for s in range(1, 1 << m) if bin(s).count("1") >= 2]
    pmi_w = float(pmi_weight)

    pred = np.zeros((n, c), dtype=bool)
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        bsz = end - start
        pb = np.clip(p_top[start:end], 1e-6, 1.0 - 1e-6).astype(np.float32)
        logits_b = np.log(pb / (1.0 - pb))
        energy = logits_b @ states.T
        if float(card_bias) != 0.0:
            energy += float(card_bias) * state_sizes[None, :]
        idx_b = top_idx[start:end]
        if use_pair:
            sub_p = pair_mat[idx_b[:, :, None], idx_b[:, None, :]]
            energy += float(pair_weight) * np.einsum("bmn,smn->bs", sub_p, pair_in_s)

        # Add shrunk higher-order PMI energy for matched Train atoms.
        pmi_e = np.zeros((bsz, 1 << m), dtype=np.float32)
        for bi in range(bsz):
            row_idx = idx_b[bi]
            for s_idx, bits in multi_state_bits:
                key = tuple(sorted(int(row_idx[j]) for j in bits))
                val = pmi_table.get(key)
                if val is not None:
                    pmi_e[bi, s_idx] = val
        energy += pmi_w * pmi_e

        illegal_cand = None
        if mutex is not None:
            sub_m = mutex[idx_b[:, :, None], idx_b[:, None, :]]
            illegal_cand = np.einsum("bmn,smn->bs", sub_m, pair_in_c) > 0
            illegal_states = np.concatenate([np.zeros((bsz, 1), dtype=bool), illegal_cand], axis=1)
            energy[illegal_states] = -1e9
        energy -= energy.max(axis=1, keepdims=True)
        py = np.exp(energy)
        if mutex is not None:
            py[illegal_states] = 0.0
        py /= np.maximum(py.sum(axis=1, keepdims=True), 1e-12)
        exp_j = py @ j_mat
        if illegal_cand is not None:
            exp_j[illegal_cand] = -1.0
        best_s = cand_s[exp_j.argmax(axis=1)] > 0.5
        rows = np.arange(start, end)[:, None]
        pred[rows, idx_b] = best_s
    return pred


def fine39_implied_axis_logits(cal_logits_39, proj_39x15):
    """Convert calibrated fine39 logits to implied 15-axis noisy-OR logits."""
    p = np.clip(sigmoid(cal_logits_39), 1e-6, 1.0 - 1e-6)
    n, a = p.shape[0], proj_39x15.shape[1]
    out = np.zeros((n, a), dtype=np.float64)
    for ax in range(a):
        cols = np.flatnonzero(proj_39x15[:, ax])
        p_any = 1.0 - np.prod(1.0 - p[:, cols], axis=1)
        out[:, ax] = logit(p_any)
    return out


def summarize_dual_track(name, y_val, pred, clusters_val, labels, mutex=None):
    no1272 = clusters_val != 1272
    j_all = sample_jaccard(y_val, pred)
    j_no = sample_jaccard(y_val[no1272], pred[no1272])
    if mutex is not None:
        bio = partial_label_bio_eval(y_val, pred, labels)
        print(
            f"  {name:34s} | FullVal={j_all:7.4f}% | No1272={j_no:7.4f}% | "
            f"BioAx={bio['bio_axis_jaccard_pct']:6.2f}% | Partial={bio['partial_label_jaccard_pct']:6.2f}% | "
            f"GZ={bio['granularity_only_zero_rows']:3d} | CZ={bio['cross_axis_zero_rows']:4d} | Ill={bio['illegal_mutex_rows']}"
        )
    else:
        print(f"  {name:34s} | FullVal={j_all:7.4f}% | No1272={j_no:7.4f}%")
    return {"full_val_pct": round(float(j_all), 4), "no1272_pct": round(float(j_no), 4)}


def load_seed_probs(run_dir, task, seeds=(42, 43, 44), stem="best_validation.npz"):
    out = []
    row_id = None
    for s in seeds:
        p = next((run_dir / f"{task}_s{s}").rglob(stem))
        with np.load(p, allow_pickle=False) as z:
            out.append(np.asarray(z["probabilities"], dtype=np.float64))
            rid = np.asarray(z["row_id"])
            if row_id is None:
                row_id = rid
            elif not np.array_equal(row_id, rid):
                raise ValueError(f"row_id mismatch for {p}")
    return out, row_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/v2_final_3seed_cos65_20261204_110739")
    parser.add_argument("--data-root", default="data/therapeutic_2025_v2")
    parser.add_argument("--stem", default="best_validation.npz",
                        help="Validation npz filename (e.g. best_validation.npz or best_macro_ap_validation.npz)")
    parser.add_argument("--top-m", type=int, default=8)
    parser.add_argument("--pmi-tau", type=float, default=20.0)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    f39 = PeptideData(args.data_root, "fine39")
    m15 = PeptideData(args.data_root, "major15")

    tr39, va39 = f39.indices("train"), f39.indices("val")
    tr15, va15 = m15.indices("train"), m15.indices("val")
    labels39, labels15 = list(f39.labels), list(m15.labels)
    y39_va = f39.y[va39].astype(bool)
    y15_va = m15.y[va15].astype(bool)
    cl39_va = np.asarray(f39.clusters[va39])
    cl15_va = np.asarray(m15.clusters[va15])

    st39 = label_statistics(f39.y[tr39], f39.clusters[tr39], labels39)
    st15 = label_statistics(m15.y[tr15], m15.clusters[tr15], labels15)
    logw39 = np.log(np.maximum(np.asarray(st39["positive_weights"], dtype=np.float64), 1e-6))
    logw15 = np.log(np.maximum(np.asarray(st15["positive_weights"], dtype=np.float64), 1e-6))
    mutex39 = granularity_mutex_matrix(labels39)
    pair39 = compute_train_pair_coupling(f39.y[tr39], mutex_matrix=mutex39, smoothing=25.0, clip=4.0)
    pair15 = compute_train_pair_coupling(m15.y[tr15], mutex_matrix=None, smoothing=25.0, clip=4.0)
    pmi39 = build_shrunk_pmi_table(f39.y[tr39], mutex_matrix=mutex39, tau=args.pmi_tau, clip=6.0)
    proj39 = np.asarray(function_projection(labels39, "fine39"), dtype=bool)

    probs39, rid39 = load_seed_probs(run_dir, "fine39", stem=args.stem)
    probs15, rid15 = load_seed_probs(run_dir, "major15", stem=args.stem)
    if not np.array_equal(rid39, f39.rows[va39]) or not np.array_equal(rid15, m15.rows[va15]):
        raise ValueError("row_id alignment mismatch against dataset Validation split")

    # Map major15 Val rows -> exact fine39 Val row order
    m15_pos = {int(r): i for i, r in enumerate(rid15)}
    align15 = np.array([m15_pos[int(r)] for r in rid39], dtype=np.int64)
    probs15_aligned = [p[align15] for p in probs15]
    y15_va_aligned = y15_va[align15]

    print(f"=== [1] major15 (v2 Val, stem={args.stem}) 3-Seed Baseline ===")
    ens15 = eval_5fold_b0(probs15, y15_va, cl15_va, logw15, labels15, None, pair15, top_m=args.top_m)
    print(f"  major15 3-Seed Ensemble: Raw={ens15['raw050_pct']:.4f}% | EJ={ens15['ej_pct']:.4f}% | OOF_StructEJ={ens15['structured_ej_pct']:.4f}% | folds={ens15['fold_pair_card']}")

    print(f"\n=== [2] fine39 (v2 Val, stem={args.stem}, pmi_atoms={len(pmi39)}) 5-Fold OOF Falsification ===")
    folds = cluster_folds(cl39_va, k=5, seed=42)
    lg39_list = [logit(p) for p in probs39]
    lg15_list = [logit(p) for p in probs15_aligned]

    oof_cal39 = np.zeros_like(probs39[0], dtype=np.float64)
    oof_cal15 = np.zeros_like(probs15_aligned[0], dtype=np.float64)
    oof_pred_struct = np.zeros_like(y39_va, dtype=bool)
    oof_pred_pmi = np.zeros_like(y39_va, dtype=bool)
    oof_pred_m15_gate = np.zeros_like(y39_va, dtype=bool)
    oof_pred_combo = np.zeros_like(y39_va, dtype=bool)

    fold_struct_p, fold_pmi_p, fold_m15_g, fold_combo_p = [], [], [], []
    for f in range(5):
        tr, va = folds != f, folds == f
        # Calibrate fine39 3-seed blend inside fold tr
        c39_tr = np.zeros((tr.sum(), len(labels39)), dtype=np.float64)
        c39_va = np.zeros((va.sum(), len(labels39)), dtype=np.float64)
        for lg in lg39_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y39_va[tr].astype(np.float32), logw39)
            c39_tr += (a * lg[tr] + b0 - b1 * logw39[None, :]) / len(lg39_list)
            c39_va += (a * lg[va] + b0 - b1 * logw39[None, :]) / len(lg39_list)
        oof_cal39[va] = c39_va

        # Calibrate major15 3-seed blend inside fold tr
        c15_tr = np.zeros((tr.sum(), len(labels15)), dtype=np.float64)
        c15_va = np.zeros((va.sum(), len(labels15)), dtype=np.float64)
        for lg in lg15_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y15_va_aligned[tr].astype(np.float32), logw15)
            c15_tr += (a * lg[tr] + b0 - b1 * logw15[None, :]) / len(lg15_list)
            c15_va += (a * lg[va] + b0 - b1 * logw15[None, :]) / len(lg15_list)
        oof_cal15[va] = c15_va

        p39_tr, p39_va = sigmoid(c39_tr), sigmoid(c39_va)

        # (A) Baseline 3-Seed StructEJ
        pw, cb = fit_pair_and_card_grid(p39_tr, y39_va[tr], mutex39, pair39, top_m=args.top_m)
        fold_struct_p.append((pw, cb))
        oof_pred_struct[va] = expected_jaccard_decode(
            p39_va, top_m=args.top_m, mutex_matrix=mutex39, pair_matrix=pair39, pair_weight=pw, card_bias=cb,
        )

        # (B) Shrunk PMI-Atom-EJ (tune pmi_weight on top of fold's (pw, cb) + nearby pair_weight)
        best_pmi = (pw, cb, 0.0)
        best_j = -1.0
        for pw_c in sorted({0.0, pw}):
            for pmi_w in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
                pr = pmi_atom_ej_decode(
                    p39_tr, top_m=args.top_m, mutex_matrix=mutex39,
                    pair_matrix=pair39, pair_weight=pw_c, card_bias=cb,
                    pmi_table=pmi39, pmi_weight=pmi_w,
                )
                j = sample_jaccard(y39_va[tr], pr)
                if j > best_j + 1e-9:
                    best_j = j
                    best_pmi = (pw_c, cb, pmi_w)
        fold_pmi_p.append(best_pmi)
        oof_pred_pmi[va] = pmi_atom_ej_decode(
            p39_va, top_m=args.top_m, mutex_matrix=mutex39,
            pair_matrix=pair39, pair_weight=best_pmi[0], card_bias=best_pmi[1],
            pmi_table=pmi39, pmi_weight=best_pmi[2],
        )

        # (C) Residual major15 axis-disagreement gating (1 global scalar gamma)
        ax_diff_tr = (c15_tr - fine39_implied_axis_logits(c39_tr, proj39)) @ proj39.T.astype(np.float64)
        ax_diff_va = (c15_va - fine39_implied_axis_logits(c39_va, proj39)) @ proj39.T.astype(np.float64)
        best_g, best_gj = 0.0, -1.0
        for g in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
            pr = expected_jaccard_decode(
                sigmoid(c39_tr + g * ax_diff_tr), top_m=args.top_m,
                mutex_matrix=mutex39, pair_matrix=pair39, pair_weight=pw, card_bias=cb,
            )
            j = sample_jaccard(y39_va[tr], pr)
            if j > best_gj + 1e-9:
                best_gj = j
                best_g = g
        fold_m15_g.append(best_g)
        oof_pred_m15_gate[va] = expected_jaccard_decode(
            sigmoid(c39_va + best_g * ax_diff_va), top_m=args.top_m,
            mutex_matrix=mutex39, pair_matrix=pair39, pair_weight=pw, card_bias=cb,
        )

        # (D) Combo: major15 gate + Shrunk PMI-Atom-EJ
        p_g_tr = sigmoid(c39_tr + best_g * ax_diff_tr)
        p_g_va = sigmoid(c39_va + best_g * ax_diff_va)
        best_c = (pw, cb, 0.0)
        best_cj = -1.0
        for pw_c in sorted({0.0, pw}):
            for pmi_w in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
                pr = pmi_atom_ej_decode(
                    p_g_tr, top_m=args.top_m, mutex_matrix=mutex39,
                    pair_matrix=pair39, pair_weight=pw_c, card_bias=cb,
                    pmi_table=pmi39, pmi_weight=pmi_w,
                )
                j = sample_jaccard(y39_va[tr], pr)
                if j > best_cj + 1e-9:
                    best_cj = j
                    best_c = (pw_c, cb, pmi_w)
        fold_combo_p.append((best_g, *best_c))
        oof_pred_combo[va] = pmi_atom_ej_decode(
            p_g_va, top_m=args.top_m, mutex_matrix=mutex39,
            pair_matrix=pair39, pair_weight=best_c[0], card_bias=best_c[1],
            pmi_table=pmi39, pmi_weight=best_c[2],
        )

    raw_blend = sum(probs39) / len(probs39)
    summarize_dual_track("3-Seed Raw @0.50", y39_va, raw_blend >= 0.50, cl39_va, labels39, mutex39)
    summarize_dual_track("3-Seed Baseline StructEJ (OOF)", y39_va, oof_pred_struct, cl39_va, labels39, mutex39)
    summarize_dual_track("3-Seed + Shrunk PMI-Atom-EJ (OOF)", y39_va, oof_pred_pmi, cl39_va, labels39, mutex39)
    summarize_dual_track("3-Seed + major15 Axis Gate (OOF)", y39_va, oof_pred_m15_gate, cl39_va, labels39, mutex39)
    summarize_dual_track("3-Seed + major15 + PMI-Atom (OOF)", y39_va, oof_pred_combo, cl39_va, labels39, mutex39)
    print(f"\n  fold_struct (pw,cb):       {fold_struct_p}")
    print(f"  fold_pmi (pw,cb,pmi_w):    {fold_pmi_p}")
    print(f"  fold_m15_gate (gamma):     {fold_m15_g}")
    print(f"  fold_combo (g,pw,cb,pmi):  {fold_combo_p}")

    # Full-Val overfitting check using median fold params
    med_g = float(np.median(fold_m15_g))
    med_pw = float(np.median([x[1] for x in fold_combo_p]))
    med_cb = float(np.median([x[2] for x in fold_combo_p]))
    med_pmi = float(np.median([x[3] for x in fold_combo_p]))
    ax_diff_all = (oof_cal15 - fine39_implied_axis_logits(oof_cal39, proj39)) @ proj39.T.astype(np.float64)
    pred_full_check = pmi_atom_ej_decode(
        sigmoid(oof_cal39 + med_g * ax_diff_all), top_m=args.top_m,
        mutex_matrix=mutex39, pair_matrix=pair39, pair_weight=med_pw, card_bias=med_cb,
        pmi_table=pmi39, pmi_weight=med_pmi,
    )
    print("\n=== [3] Overfitting Check (Median-Param Full-Val vs OOF) ===")
    summarize_dual_track("Combo Median-Param (Full-Val)", y39_va, pred_full_check, cl39_va, labels39, mutex39)


if __name__ == "__main__":
    main()
