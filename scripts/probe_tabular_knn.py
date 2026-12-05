"""Fast-Kill CPU Probe (Track 2): Raw Non-Neural Physchem-515 + 3D-Struct-25 Cosine-kNN.

Zero GPU, ~5s on CPU (BLAS matmul). Tests whether raw physical/3D-structural similarity
(free of Neural Collapse) adds orthogonal gain—especially on <0.50 low-homology orphans—
directly on top of our 65.78% champion (3-Seed ESM2 + W4View Align-kNN + S1 ExactMutex).
"""

import argparse
import faulthandler
import os
import time
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import torch

torch.set_num_threads(1)

from mfp_nova.bio_taxonomy import granularity_mutex_matrix
from mfp_nova.data import PeptideData
from mfp_nova.decisions import compute_train_pair_coupling, expected_jaccard_decode
from mfp_nova.multimodal import function_projection, label_statistics
from probe_seq_align_knn import (
    eval_ranking,
    knn_probabilities,
    load_seed_probs,
    mutex_implied_axis_logits,
    print_row,
    read_chem5_flags,
    s1_axis_pot_decode,
)
from probe_stage2b_offline import cluster_folds, fit_prior_aware_bce, logit, sample_jaccard, sigmoid
from probe_stage5_b0 import fit_pair_and_card_grid


def zscore_and_l2(x_tr, av_tr, x_va, av_va):
    """Train-only median imputation + Z-score + clip[-5, 5] + L2 normalization (zero leakage)."""
    tr = x_tr.astype(np.float64, copy=True)
    va = x_va.astype(np.float64, copy=True)
    tr[~av_tr] = np.nan
    va[~av_va] = np.nan
    med = np.nanmedian(tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    tr = np.where(np.isfinite(tr), tr, med[None, :])
    va = np.where(np.isfinite(va), va, med[None, :])
    mu = tr.mean(axis=0)
    sd = tr.std(axis=0)
    keep = sd > 1e-6
    tr = np.clip((tr[:, keep] - mu[keep]) / sd[keep], -5.0, 5.0).astype(np.float32)
    va = np.clip((va[:, keep] - mu[keep]) / sd[keep], -5.0, 5.0).astype(np.float32)
    # Zero out rows where entire block was missing (e.g. no 3D structure)
    tr_ok = av_tr.any(axis=1)
    va_ok = av_va.any(axis=1)
    tr[~tr_ok] = 0.0
    va[~va_ok] = 0.0
    tr /= np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-6)
    va /= np.maximum(np.linalg.norm(va, axis=1, keepdims=True), 1e-6)
    return tr, va, tr_ok, va_ok


def cosine_topk(q_norm, t_norm, top_k=32, batch=1024):
    """Exact BLAS cosine top-K on CPU (<1s for 8529 x 39455)."""
    nq = len(q_norm)
    idx_out = np.full((nq, top_k), -1, dtype=np.int32)
    sc_out = np.full((nq, top_k), -1.0, dtype=np.float32)
    t_T = np.ascontiguousarray(t_norm.T)
    for start in range(0, nq, batch):
        end = min(start + batch, nq)
        sim = q_norm[start:end] @ t_T  # (B, Nt)
        part = np.argpartition(-sim, top_k, axis=1)[:, :top_k]
        part_sc = np.take_along_axis(sim, part, axis=1)
        order = np.argsort(-part_sc, axis=1)
        idx_out[start:end] = np.take_along_axis(part, order, axis=1)
        sc_out[start:end] = np.take_along_axis(part_sc, order, axis=1)
    return idx_out, sc_out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/therapeutic_2025_v2")
    parser.add_argument("--tab-cache", default="runs/_cache/v2_val_train_tab_top32.npz")
    parser.add_argument("--sw-cache", default="runs/_cache/v2_val_train_sw_top64.npz")
    parser.add_argument("--extra-cache", default="runs/_cache/v2_val_train_align_extra_top64.npz")
    parser.add_argument("--run-dir", default="runs/v2_final_3seed_cos65_20261204_110739")
    args = parser.parse_args()

    t0 = time.time()
    f39 = PeptideData(args.data_root, "fine39")
    tr39, va39 = f39.indices("train"), f39.indices("val")
    labels39 = list(f39.labels)
    y_tr = f39.y[tr39].astype(bool)
    y_va = f39.y[va39].astype(bool)
    cl_va = np.asarray(f39.clusters[va39], dtype=np.int64)
    rid_tr, rid_va = f39.rows[tr39], f39.rows[va39]
    d_tr = np.asarray(f39.d_mask[tr39]).any(axis=1)
    d_va = np.asarray(f39.d_mask[va39]).any(axis=1)
    chem5_tr = read_chem5_flags(args.data_root, rid_tr, d_tr)
    chem5_va = read_chem5_flags(args.data_root, rid_va, d_va)

    pos_cnt = y_tr.sum(axis=0)
    tail_mask = pos_cnt < 200
    prior = (pos_cnt.astype(np.float64) + 0.5) / (len(y_tr) + 1.0)
    st39 = label_statistics(f39.y[tr39], f39.clusters[tr39], labels39)
    logw39 = np.log(np.maximum(np.asarray(st39["positive_weights"], dtype=np.float64), 1e-6))
    mutex39 = granularity_mutex_matrix(labels39)
    pair39 = compute_train_pair_coupling(f39.y[tr39], mutex_matrix=mutex39, smoothing=25.0, clip=4.0)
    proj39 = np.asarray(function_projection(labels39, "fine39"), dtype=bool)

    tab_cache = Path(args.tab_cache)
    if tab_cache.exists():
        print(f"[Cache] Loading {tab_cache}", flush=True)
        zt = np.load(tab_cache, allow_pickle=False)
        if not np.array_equal(zt["rid_va"], rid_va) or not np.array_equal(zt["rid_tr"], rid_tr):
            raise ValueError("Tabular cache row_id mismatch")
        idx_p, sc_p = zt["idx_p"], zt["sc_p"]
        idx_s, sc_s = zt["idx_s"], zt["sc_s"]
        idx_b, sc_b = zt["idx_b"], zt["sc_b"]
    else:
        tab = np.load(Path(args.data_root) / "arrays/tabular_raw.npz", allow_pickle=False)
        if not np.array_equal(tab["row_id"], f39.rows):
            raise ValueError("tabular_raw row_id mismatch")
        x_all, av_all = tab["X"], tab["value_available"]
        n_phys = int(tab["physchem_columns_count"])

        phys_tr, phys_va, _, _ = zscore_and_l2(x_all[tr39, :n_phys], av_all[tr39, :n_phys], x_all[va39, :n_phys], av_all[va39, :n_phys])
        str_tr, str_va, _, _ = zscore_and_l2(x_all[tr39, n_phys:], av_all[tr39, n_phys:], x_all[va39, n_phys:], av_all[va39, n_phys:])
        both_tr, both_va, _, _ = zscore_and_l2(x_all[tr39], av_all[tr39], x_all[va39], av_all[va39])

        idx_p, sc_p = cosine_topk(phys_va, phys_tr, top_k=32)
        idx_s, sc_s = cosine_topk(str_va, str_tr, top_k=32)
        idx_b, sc_b = cosine_topk(both_va, both_tr, top_k=32)
        tab_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tab_cache, rid_va=rid_va, rid_tr=rid_tr,
                            idx_p=idx_p, sc_p=sc_p, idx_s=idx_s, sc_s=sc_s, idx_b=idx_b, sc_b=sc_b)
        print(f"[Compute] Exact 3-view Tabular Cosine-kNN finished & cached in {time.time() - t0:.1f}s", flush=True)

    print("\n=== [Part A] Standalone Raw Physchem-515 / 3D-Struct-25 Cosine-kNN (0 PLM, 0 Align) ===", flush=True)
    p_phys = knn_probabilities(idx_p, sc_p, y_tr, prior, top_k=16, tau=14.0, alpha0=0.05, chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
    p_str = knn_probabilities(idx_s, sc_s, y_tr, prior, top_k=16, tau=14.0, alpha0=0.05, chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
    p_both = knn_probabilities(idx_b, sc_b, y_tr, prior, top_k=16, tau=14.0, alpha0=0.05, chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
    for name, pp in [("Physchem-515 + Chem5", p_phys), ("Struct3D-25  + Chem5", p_str), ("Tabular-540  + Chem5", p_both)]:
        mac, tail, mic, t1 = eval_ranking(y_va, pp, tail_mask)
        print(f"  {name:24s} | MacroAP={mac:6.2f}% | Tail18={tail:6.2f}% | MicroAP={mic:6.2f}% | Top1={t1:6.2f}%", flush=True)

    # Check if blending Tabular-540 with Sequence Alignment improves standalone non-neural AP!
    sw_path, ex_path = Path(args.sw_cache), Path(args.extra_cache)
    if not (sw_path.exists() and ex_path.exists() and Path(args.run_dir).exists()):
        print("[Info] Alignment caches or run-dir missing; skipping Part B.", flush=True)
        return

    z1, z2 = np.load(sw_path, allow_pickle=False), np.load(ex_path, allow_pickle=False)
    views = {
        "BLOSUM62_sw": (z1["blo_sym_idx"], z1["blo_sym_sc"]),
        "PAM30_sw": (z1["pam_sym_idx"], z1["pam_sym_sc"]),
        "BioPhys_sw": (z2["bio_sym_idx"], z2["bio_sym_sc"]),
        "BLOSUM62_nw": (z2["nw_sym_idx"], z2["nw_sym_sc"]),
    }
    w_4v = {"BLOSUM62_sw": 0.40, "PAM30_sw": 0.25, "BioPhys_sw": 0.20, "BLOSUM62_nw": 0.15}
    p_align = sum(
        w_4v[k] * knn_probabilities(ni, ns, y_tr, prior, top_k=16, tau=12.0, alpha0=0.05,
                                    chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
        for k, (ni, ns) in views.items()
    )
    p_mix = 0.75 * p_align + 0.25 * p_both
    mac0, tail0, mic0, t10 = eval_ranking(y_va, p_align, tail_mask)
    mac1, tail1, mic1, t11 = eval_ranking(y_va, p_mix, tail_mask)
    print(f"  {'Align-4V alone':24s} | MacroAP={mac0:6.2f}% | Tail18={tail0:6.2f}% | MicroAP={mic0:6.2f}% | Top1={t10:6.2f}%")
    print(f"  {'0.75 Align + 0.25 Tab540':24s} | MacroAP={mac1:6.2f}% ({mac1-mac0:+.2f}) | Tail18={tail1:6.2f}% ({tail1-tail0:+.2f}) | MicroAP={mic1:6.2f}% ({mic1-mic0:+.2f}) | Top1={t11:6.2f}% ({t11-t10:+.2f})", flush=True)

    # Part B: Strict 5-Fold OOF incremental test ON TOP OF our 65.78% champion!
    faulthandler.dump_traceback_later(30, repeat=True)
    print("[Step B1] Loading fine39 & major15 Val probabilities...", flush=True)
    run_dir = Path(args.run_dir)
    probs39, rid39 = load_seed_probs(run_dir, "fine39")
    m15 = PeptideData(args.data_root, "major15")
    tr15, va15 = m15.indices("train"), m15.indices("val")
    st15 = label_statistics(m15.y[tr15], m15.clusters[tr15], list(m15.labels))
    logw15 = np.log(np.maximum(np.asarray(st15["positive_weights"], dtype=np.float64), 1e-6))
    probs15, rid15 = load_seed_probs(run_dir, "major15")
    align15 = np.array([{int(r): i for i, r in enumerate(rid15)}[int(r)] for r in rid39], dtype=np.int64)
    y15_va = m15.y[va15][align15].astype(np.float32)
    lg15_list = [logit(p[align15]) for p in probs15]
    tr39_in_m15 = np.array([{int(r): i for i, r in enumerate(m15.rows)}[int(r)] for r in rid_tr], dtype=np.int64)
    y15_tr = m15.y[tr39_in_m15].astype(bool)
    prior15 = (y15_tr.sum(axis=0).astype(np.float64) + 0.5) / (len(y15_tr) + 1.0)

    print("[Step B2] Computing major15 Align/Tabular kNN...", flush=True)
    p15_align = sum(
        w_4v[k] * knn_probabilities(ni, ns, y15_tr, prior15, top_k=16, tau=12.0, alpha0=0.05,
                                    chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
        for k, (ni, ns) in views.items()
    )
    p15_tab = knn_probabilities(idx_b, sc_b, y15_tr, prior15, top_k=16, tau=14.0, alpha0=0.05,
                                chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)

    folds = cluster_folds(cl_va, k=5, seed=42)
    lg39_list = [logit(p) for p in probs39]
    s_max_pam = z1["pam_sym_sc"][:, 0]
    s_gate = (0.40 * z1["blo_sym_sc"][:, 0] + 0.25 * s_max_pam
              + 0.20 * z2["bio_sym_sc"][:, 0] + 0.15 * np.clip(z2["nw_sym_sc"][:, 0], 0.0, 1.0))
    s_tab = sc_b[:, 0]

    lg_al, lg_tb, lg_p, lg_s = logit(p_align), logit(p_both), logit(p_phys), logit(p_str)
    lg_al15, lg_tb15 = logit(p15_align), logit(p15_tab)

    oof_champ = np.zeros_like(y_va, dtype=bool)
    oof_plus_tab = np.zeros_like(y_va, dtype=bool)
    oof_plus_tab_s1 = np.zeros_like(y_va, dtype=bool)
    oof_champ_s1 = np.zeros_like(y_va, dtype=bool)
    oof_z_c = np.zeros((len(y_va), 39), dtype=np.float64)
    oof_z_t = np.zeros((len(y_va), 39), dtype=np.float64)
    fold_tab_g = []

    print("\n=== [Part B] Strict 5-Fold OOF Incremental Test: +Tabular-540 kNN on Top of 65.78% Champion ===", flush=True)
    for f in range(5):
        tf = time.time()
        tr, va = folds != f, folds == f
        c39_tr = np.zeros((tr.sum(), 39), dtype=np.float64)
        c39_va = np.zeros((va.sum(), 39), dtype=np.float64)
        for lg in lg39_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y_va[tr].astype(np.float32), logw39)
            c39_tr += (a * lg[tr] + b0 - b1 * logw39[None, :]) / len(lg39_list)
            c39_va += (a * lg[va] + b0 - b1 * logw39[None, :]) / len(lg39_list)
        pw0, cb0 = fit_pair_and_card_grid(sigmoid(c39_tr), y_va[tr], mutex39, pair39, top_m=8)

        # Calibrate Align-kNN and Tabular-kNN strictly on tr
        aa, b0a, b1a = fit_prior_aware_bce(lg_al[tr], y_va[tr].astype(np.float32), logw39)
        zal_tr, zal_va = aa * lg_al[tr] + b0a - b1a * logw39[None, :], aa * lg_al[va] + b0a - b1a * logw39[None, :]
        at, b0t, b1t = fit_prior_aware_bce(lg_tb[tr], y_va[tr].astype(np.float32), logw39)
        ztb_tr, ztb_va = at * lg_tb[tr] + b0t - b1t * logw39[None, :], at * lg_tb[va] + b0t - b1t * logw39[None, :]

        # Champion conf_2d Align-kNN (focused grid)
        unc_tr = (1.0 - sigmoid(c39_tr).max(axis=1))[:, None]
        unc_va = (1.0 - sigmoid(c39_va).max(axis=1))[:, None]
        best_cfg, best_j = (0.22, 0.35, 0.45), -1.0
        for s0 in (0.35, 0.45, 0.55):
            gt = sigmoid(10.0 * (s_gate[tr] - s0))[:, None]
            for lam in (0.22, 0.30, 0.38):
                for u_w in (0.35, 0.70):
                    w_tr = np.clip(lam * gt * (1.0 + u_w * unc_tr), 0.0, 0.65)
                    z_try = (1.0 - w_tr) * c39_tr + w_tr * zal_tr
                    j = sample_jaccard(y_va[tr], expected_jaccard_decode(sigmoid(z_try), 8, mutex39, pair39, pw0, cb0))
                    if j > best_j:
                        best_j, best_cfg = j, (lam, u_w, s0)
        lam, u_w, s0 = best_cfg
        w_tr = np.clip(lam * sigmoid(10.0 * (s_gate[tr] - s0))[:, None] * (1.0 + u_w * unc_tr), 0.0, 0.65)
        w_va = np.clip(lam * sigmoid(10.0 * (s_gate[va] - s0))[:, None] * (1.0 + u_w * unc_va), 0.0, 0.65)
        zc_tr = (1.0 - w_tr) * c39_tr + w_tr * zal_tr
        zc_va = (1.0 - w_va) * c39_va + w_va * zal_va
        pw_c, cb_c = fit_pair_and_card_grid(sigmoid(zc_tr), y_va[tr], mutex39, pair39, top_m=8)
        oof_z_c[va] = zc_va
        oof_champ[va] = expected_jaccard_decode(sigmoid(zc_va), 8, mutex39, pair39, pw_c, cb_c)

        # Add Tabular-540 kNN gated by tabular cosine similarity s_tab (2 scalars: lt, st0 fitted on tr)
        best_tcfg, best_tj = (0.0, 0.55), -1.0
        for st0 in (0.45, 0.60, 0.72):
            gtb = sigmoid(10.0 * (s_tab[tr] - st0))[:, None]
            for lt in (0.0, 0.08, 0.16, 0.25):
                wt = lt * gtb
                z_try = (1.0 - wt) * zc_tr + wt * ztb_tr
                j = sample_jaccard(y_va[tr], expected_jaccard_decode(sigmoid(z_try), 8, mutex39, pair39, pw_c, cb_c))
                if j > best_tj:
                    best_tj, best_tcfg = j, (lt, st0)
        lt, st0 = best_tcfg
        fold_tab_g.append((lt, st0))
        wt_tr = lt * sigmoid(10.0 * (s_tab[tr] - st0))[:, None]
        wt_va = lt * sigmoid(10.0 * (s_tab[va] - st0))[:, None]
        zt_tr = (1.0 - wt_tr) * zc_tr + wt_tr * ztb_tr
        zt_va = (1.0 - wt_va) * zc_va + wt_va * ztb_va
        oof_z_t[va] = zt_va
        oof_plus_tab[va] = expected_jaccard_decode(sigmoid(zt_va), 8, mutex39, pair39, pw_c, cb_c)

        # S1 ExactMutex for Champion vs Champion + Tab540
        c15_tr = np.zeros((tr.sum(), 15), dtype=np.float64)
        c15_va = np.zeros((va.sum(), 15), dtype=np.float64)
        for lg in lg15_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y15_va[tr], logw15)
            c15_tr += (a * lg[tr] + b0 - b1 * logw15[None, :]) / len(lg15_list)
            c15_va += (a * lg[va] + b0 - b1 * logw15[None, :]) / len(lg15_list)
        a15, b015, b115 = fit_prior_aware_bce(lg_al15[tr], y15_va[tr], logw15)
        zk15_tr, zk15_va = a15 * lg_al15[tr] + b015 - b115 * logw15[None, :], a15 * lg_al15[va] + b015 - b115 * logw15[None, :]
        g15_tr, g15_va = 0.25 * sigmoid(10.0 * (s_gate[tr] - 0.45))[:, None], 0.25 * sigmoid(10.0 * (s_gate[va] - 0.45))[:, None]
        m15_tr, m15_va = (1.0 - g15_tr) * c15_tr + g15_tr * zk15_tr, (1.0 - g15_va) * c15_va + g15_va * zk15_va

        for tag, z_a_tr, z_a_va, m_tr, m_va, out_arr in [
            ("champ", zc_tr, zc_va, m15_tr, m15_va, oof_champ_s1),
            ("tab", zt_tr, zt_va, m15_tr, m15_va, oof_plus_tab_s1),
        ]:
            d15_tr = m_tr - mutex_implied_axis_logits(z_a_tr, proj39, labels39)
            d15_va = m_va - mutex_implied_axis_logits(z_a_va, proj39, labels39)
            best_g1, best_j1 = 0.0, -1.0
            for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                j = sample_jaccard(y_va[tr], s1_axis_pot_decode(z_a_tr, d15_tr, proj39, 8, mutex39, pair39, pw_c, cb_c, gs1))
                if j > best_j1:
                    best_j1, best_g1 = j, gs1
            out_arr[va] = s1_axis_pot_decode(z_a_va, d15_va, proj39, 8, mutex39, pair39, pw_c, cb_c, best_g1)
        print(f"  [Fold {f + 1}/5] tab=(lt={lt}, st0={st0}) done in {time.time() - tf:.1f}s", flush=True)

    m0, t0, mi0, top0 = eval_ranking(y_va, sigmoid(oof_z_c), tail_mask)
    m1, t1, mi1, top1 = eval_ranking(y_va, sigmoid(oof_z_t), tail_mask)
    print(f"  Selected fold Tabular (lt, st0): {fold_tab_g}")
    print(f"  OOF Ranking Champion      : MacroAP={m0:.2f}% | Tail18={t0:.2f}% | MicroAP={mi0:.2f}% | Top1={top0:.2f}%")
    print(f"  OOF Ranking +Tabular-540  : MacroAP={m1:.2f}% ({m1-m0:+.2f}) | Tail18={t1:.2f}% ({t1-t0:+.2f}) | MicroAP={mi1:.2f}% ({mi1-mi0:+.2f}) | Top1={top1:.2f}% ({top1-top0:+.2f})\n")
    print_row("0. Champion (Align-kNN) [fine39]", y_va, oof_champ, cl_va, labels39, s_max_pam, d_va)
    print_row("1. +Tabular-540 kNN     [fine39]", y_va, oof_plus_tab, cl_va, labels39, s_max_pam, d_va)
    print_row("2. Champion (Align-kNN) [+S1]", y_va, oof_champ_s1, cl_va, labels39, s_max_pam, d_va)
    print_row("3. +Tabular-540 kNN     [+S1]", y_va, oof_plus_tab_s1, cl_va, labels39, s_max_pam, d_va)


if __name__ == "__main__":
    main()
