"""Fast-Kill Gate-3 (Zero-Retrain on Full Model): Test Swiss-Prot Precursor Context Delta on Top of Champion.

Runs in `MFP-Nova` env (~30s on CPU, or ~10s on 1 GPU) with ZERO Test access:
1. Reads cached paired ESMC-600M (L12+L22) embeddings (`runs/_cache/v2_swissprot_esmc_l12_22_5stat.npz`)
   for the 8,273 matched Train and 1,835 matched Val peptides.
2. Fits paired predictors strictly on matched Train (zero Val peeking):
   - Exact closed-form Ridge (multi-output, cluster-CV tuned alpha) for `x_iso` vs `x_pre` vs `[x_iso, x_pre]`
   - Compact PyTorch BCE+WD Bottleneck MLP (`5760->256->39`) for `x_iso` vs `[x_iso, x_pre]`
3. Computes pure precursor-context delta `delta_pre = logit_pre - logit_iso` on matched Val (0 elsewhere)
   and runs strict 5-Fold Cluster OOF `StructEJ` + `S1 ExactMutex` on top of our PLM + Align-kNN stack!
   Reports BOTH Matched-1835 (and Matched-<0.50 orphans) AND FullVal-8529 / No1272!
"""

import argparse
import faulthandler
import os
import time
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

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

torch.set_num_threads(2)


def fit_ridge_oof_and_val(x_tr, y_tr, cl_tr, x_va, alphas=(1000.0, 3000.0, 8000.0), dev="cpu"):
    device = torch.device(dev)
    n, d = x_tr.shape
    c = y_tr.shape[1]
    gkf = GroupKFold(n_splits=5)
    oof = {a: np.zeros((n, c), dtype=np.float32) for a in alphas}
    Y_t = torch.from_numpy(y_tr.astype(np.float32))
    eye = torch.eye(d, device=device, dtype=torch.float32)
    for tr, va in gkf.split(x_tr, y_tr, cl_tr):
        xt = torch.from_numpy(x_tr[tr].astype(np.float32)).to(device)
        xv = torch.from_numpy(x_tr[va].astype(np.float32)).to(device)
        mu = xt.mean(dim=0, keepdim=True)
        sd = xt.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        xt, xv = (xt - mu) / sd, (xv - mu) / sd
        yt = Y_t[tr].to(device)
        ym = yt.mean(dim=0, keepdim=True)
        xtx, xty = xt.T @ xt, xt.T @ (yt - ym)
        for a in alphas:
            w = torch.linalg.solve(xtx + a * eye, xty)
            oof[a][va] = (xv @ w + ym).cpu().numpy()
    yb = y_tr > 0.5
    best_a = max(alphas, key=lambda a: float(np.mean([average_precision_score(yb[:, j], oof[a][:, j]) for j in range(c)])))
    xt_all = torch.from_numpy(x_tr.astype(np.float32)).to(device)
    xv_all = torch.from_numpy(x_va.astype(np.float32)).to(device)
    mu = xt_all.mean(dim=0, keepdim=True)
    sd = xt_all.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
    xt_all, xv_all = (xt_all - mu) / sd, (xv_all - mu) / sd
    yt_all = Y_t.to(device)
    ym_all = yt_all.mean(dim=0, keepdim=True)
    w_all = torch.linalg.solve(xt_all.T @ xt_all + best_a * eye, xt_all.T @ (yt_all - ym_all))
    val_scores = (xv_all @ w_all + ym_all).cpu().numpy()
    return oof[best_a], val_scores, best_a


def fit_mlp_bce(x_tr, y_tr, x_va, hidden=256, epochs=35, batch_size=256, lr=1e-3, wd=3e-2, seed=42, dev="cpu"):
    """Compact regularized BCE bottleneck MLP trained strictly on matched Train -> Val logits."""
    torch.manual_seed(seed)
    device = torch.device(dev)
    xt = torch.from_numpy(x_tr.astype(np.float32))
    xv = torch.from_numpy(x_va.astype(np.float32))
    mu = xt.mean(dim=0, keepdim=True)
    sd = xt.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
    xt = torch.clamp((xt - mu) / sd, -6.0, 6.0).to(device)
    xv = torch.clamp((xv - mu) / sd, -6.0, 6.0).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)

    in_dim, out_dim = xt.shape[1], yt.shape[1]
    net = nn.Sequential(
        nn.Dropout(0.30),
        nn.Linear(in_dim, hidden),
        nn.LayerNorm(hidden),
        nn.GELU(),
        nn.Dropout(0.35),
        nn.Linear(hidden, out_dim),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(xt)
    g = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size].to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        val_logits = net(xv).cpu().numpy().astype(np.float64)
    return val_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/therapeutic_2025_v2")
    parser.add_argument("--feat-cache", default="runs/_cache/v2_swissprot_esmc_l12_22_5stat.npz")
    parser.add_argument("--sw-cache", default="runs/_cache/v2_val_train_sw_top64.npz")
    parser.add_argument("--extra-cache", default="runs/_cache/v2_val_train_align_extra_top64.npz")
    parser.add_argument("--run-dir", default="runs/v2_final_3seed_cos65_20261204_110739")
    parser.add_argument("--extra-val-npz", nargs="*", default=[])
    parser.add_argument("--extra-m15-npz", nargs="*", default=[])
    parser.add_argument("--device", default="cpu")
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

    # 1) Load Swiss-Prot paired ESMC embeddings & map to Train/Val indices
    fz = np.load(args.feat_cache, allow_pickle=False)
    f_rid = fz["row_id"].astype(np.int64)
    f_val = fz["is_val"].astype(bool)
    x_iso_all = fz["x_iso"].astype(np.float32)
    x_pre_all = fz["x_pre"].astype(np.float32)

    all_pos = {int(r): i for i, r in enumerate(f39.rows)}
    ds_tr = np.array([all_pos[int(r)] for r in f_rid[~f_val]], dtype=np.int64)
    y_m_tr = f39.y[ds_tr].astype(np.float32)
    cl_m_tr = np.asarray(f39.clusters[ds_tr], dtype=np.int64)

    va_pos_map = {int(r): i for i, r in enumerate(rid_va)}
    va_matched_pos = np.array([va_pos_map[int(r)] for r in f_rid[f_val]], dtype=np.int64)
    va_hit_mask = np.zeros(len(rid_va), dtype=bool)
    va_hit_mask[va_matched_pos] = True

    x_iso_tr, x_iso_va = x_iso_all[~f_val], x_iso_all[f_val]
    x_pre_tr, x_pre_va = x_pre_all[~f_val], x_pre_all[f_val]
    x_cat_tr = np.concatenate([x_iso_tr, x_pre_tr - x_iso_tr], axis=1)
    x_cat_va = np.concatenate([x_iso_va, x_pre_va - x_iso_va], axis=1)

    print(f"[Fit] Matched Train={len(x_iso_tr)}, Matched Val={len(x_iso_va)} ({va_hit_mask.mean()*100:.2f}% of Val)", flush=True)
    # Ridge isolated vs precursor
    _, vp_iso_r, a_i = fit_ridge_oof_and_val(x_iso_tr, y_m_tr, cl_m_tr, x_iso_va, dev=args.device)
    _, vp_pre_r, a_p = fit_ridge_oof_and_val(x_pre_tr, y_m_tr, cl_m_tr, x_pre_va, dev=args.device)
    # MLP isolated vs [iso, pre - iso] (2-seed average for variance reduction)
    vp_iso_m = 0.5 * (
        fit_mlp_bce(x_iso_tr, y_m_tr, x_iso_va, hidden=256, epochs=35, seed=42, dev=args.device)
        + fit_mlp_bce(x_iso_tr, y_m_tr, x_iso_va, hidden=256, epochs=35, seed=43, dev=args.device)
    )
    vp_cat_m = 0.5 * (
        fit_mlp_bce(x_cat_tr, y_m_tr, x_cat_va, hidden=256, epochs=35, seed=42, dev=args.device)
        + fit_mlp_bce(x_cat_tr, y_m_tr, x_cat_va, hidden=256, epochs=35, seed=43, dev=args.device)
    )
    vp_pre_m = 0.5 * (
        fit_mlp_bce(x_pre_tr, y_m_tr, x_pre_va, hidden=256, epochs=35, seed=42, dev=args.device)
        + fit_mlp_bce(x_pre_tr, y_m_tr, x_pre_va, hidden=256, epochs=35, seed=43, dev=args.device)
    )

    y_va_m = y_va[va_matched_pos]
    for lbl, sc in [
        (f"Ridge Iso (a={a_i:g})", vp_iso_r),
        (f"Ridge Pre (a={a_p:g})", vp_pre_r),
        ("MLP Iso (2-seed)", sigmoid(vp_iso_m)),
        ("MLP Pre (2-seed)", sigmoid(vp_pre_m)),
        ("MLP [Iso, Pre-Iso]", sigmoid(vp_cat_m)),
    ]:
        ma, tl, mi, t1 = eval_ranking(y_va_m, sc, tail_mask)
        print(f"  {lbl:22s} | Matched-1835: MacroAP={ma:5.2f}% Tail18={tl:5.2f}% MicroAP={mi:5.2f}% Top1={t1:5.2f}%", flush=True)

    # Full-Val aligned delta tensors (0 on unmatched 6,694 Val rows)
    delta_ridge = np.zeros((len(y_va), 39), dtype=np.float64)
    delta_ridge[va_matched_pos] = vp_pre_r - vp_iso_r

    delta_mlp_pre_vs_iso = np.zeros((len(y_va), 39), dtype=np.float64)
    delta_mlp_pre_vs_iso[va_matched_pos] = vp_pre_m - vp_iso_m

    delta_mlp_cat_vs_iso = np.zeros((len(y_va), 39), dtype=np.float64)
    delta_mlp_cat_vs_iso[va_matched_pos] = vp_cat_m - vp_iso_m

    z_mlp_pre_full = np.zeros((len(y_va), 39), dtype=np.float64)
    z_mlp_pre_full[va_matched_pos] = vp_pre_m

    # 2) Build current Champion stack (PLMs + W4View Chem5 Align-kNN + S1 ExactMutex)
    faulthandler.dump_traceback_later(15, repeat=True)
    print(f"[B1 {time.time()-t0:.1f}s] Loading SW caches & computing fine39 Align-kNN...", flush=True)
    z1, z2 = np.load(args.sw_cache, allow_pickle=False), np.load(args.extra_cache, allow_pickle=False)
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
    s_max_pam = z1["pam_sym_sc"][:, 0]
    s_gate = (0.40 * z1["blo_sym_sc"][:, 0] + 0.25 * s_max_pam
              + 0.20 * z2["bio_sym_sc"][:, 0] + 0.15 * np.clip(z2["nw_sym_sc"][:, 0], 0.0, 1.0))

    print(f"[B2 {time.time()-t0:.1f}s] Loading fine39 Val npzs ({len(args.extra_val_npz)} extra)...", flush=True)
    run_dir = Path(args.run_dir)
    probs39, rid39 = load_seed_probs(run_dir, "fine39")
    for xp in args.extra_val_npz:
        with np.load(xp, allow_pickle=False) as z:
            if not np.array_equal(z["row_id"], rid_va):
                raise ValueError(f"row_id mismatch in {xp}")
            probs39.append(np.asarray(z["probabilities"], dtype=np.float64))

    print(f"[B3 {time.time()-t0:.1f}s] Loading major15 dataset + label_statistics...", flush=True)
    m15 = PeptideData(args.data_root, "major15")
    tr15, va15 = m15.indices("train"), m15.indices("val")
    st15 = label_statistics(m15.y[tr15], m15.clusters[tr15], list(m15.labels))
    logw15 = np.log(np.maximum(np.asarray(st15["positive_weights"], dtype=np.float64), 1e-6))
    print(f"[B4 {time.time()-t0:.1f}s] Loading major15 Val npzs ({len(args.extra_m15_npz)} extra)...", flush=True)
    probs15, rid15 = load_seed_probs(run_dir, "major15")
    for xp in args.extra_m15_npz:
        with np.load(xp, allow_pickle=False) as z:
            if not np.array_equal(z["row_id"], rid15):
                raise ValueError(f"m15 row_id mismatch in {xp}")
            probs15.append(np.asarray(z["probabilities"], dtype=np.float64))
    align15 = np.array([{int(r): i for i, r in enumerate(rid15)}[int(r)] for r in rid39], dtype=np.int64)
    y15_va = m15.y[va15][align15].astype(np.float32)
    lg15_list = [logit(p[align15]) for p in probs15]
    tr39_in_m15 = np.array([{int(r): i for i, r in enumerate(m15.rows)}[int(r)] for r in rid_tr], dtype=np.int64)
    y15_tr = m15.y[tr39_in_m15].astype(bool)
    prior15 = (y15_tr.sum(axis=0).astype(np.float64) + 0.5) / (len(y15_tr) + 1.0)
    print(f"[B5 {time.time()-t0:.1f}s] Computing major15 Align-kNN...", flush=True)
    p15_align = sum(
        w_4v[k] * knn_probabilities(ni, ns, y15_tr, prior15, top_k=16, tau=12.0, alpha0=0.05,
                                    chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
        for k, (ni, ns) in views.items()
    )

    print(f"\n=== Gate-3 Strict 5-Fold OOF on Champion ({len(probs39)} fine39 + {len(lg15_list)} major15 PLMs + Align-kNN + S1) ===", flush=True)
    folds = cluster_folds(cl_va, k=5, seed=42)
    lg39_list = [logit(p) for p in probs39]
    lg_al, lg_al15 = logit(p_align), logit(p15_align)

    # Precompute Champion (PLM + Align-kNN) calibrated logits + S1 inputs per fold
    fold_cache = []
    oof_plm_z = np.zeros((len(y_va), 39), dtype=np.float64)
    oof_champ_z = np.zeros((len(y_va), 39), dtype=np.float64)
    oof_champ_f39 = np.zeros_like(y_va, dtype=bool)
    oof_champ_s1 = np.zeros_like(y_va, dtype=bool)

    for f in range(5):
        tr, va = folds != f, folds == f
        c39_tr = np.zeros((tr.sum(), 39), dtype=np.float64)
        c39_va = np.zeros((va.sum(), 39), dtype=np.float64)
        for lg in lg39_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y_va[tr].astype(np.float32), logw39)
            c39_tr += (a * lg[tr] + b0 - b1 * logw39[None, :]) / len(lg39_list)
            c39_va += (a * lg[va] + b0 - b1 * logw39[None, :]) / len(lg39_list)
        oof_plm_z[va] = c39_va
        pw0, cb0 = fit_pair_and_card_grid(sigmoid(c39_tr), y_va[tr], mutex39, pair39, top_m=8)

        aa, b0a, b1a = fit_prior_aware_bce(lg_al[tr], y_va[tr].astype(np.float32), logw39)
        zal_tr, zal_va = aa * lg_al[tr] + b0a - b1a * logw39[None, :], aa * lg_al[va] + b0a - b1a * logw39[None, :]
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
        oof_champ_z[va] = zc_va
        oof_champ_f39[va] = expected_jaccard_decode(sigmoid(zc_va), 8, mutex39, pair39, pw_c, cb_c)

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

        d15_tr = m15_tr - mutex_implied_axis_logits(zc_tr, proj39, labels39)
        d15_va = m15_va - mutex_implied_axis_logits(zc_va, proj39, labels39)
        best_g1, best_j1 = 0.0, -1.0
        for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
            j = sample_jaccard(y_va[tr], s1_axis_pot_decode(zc_tr, d15_tr, proj39, 8, mutex39, pair39, pw_c, cb_c, gs1))
            if j > best_j1:
                best_j1, best_g1 = j, gs1
        oof_champ_s1[va] = s1_axis_pot_decode(zc_va, d15_va, proj39, 8, mutex39, pair39, pw_c, cb_c, best_g1)
        fold_cache.append((tr, va, c39_tr, c39_va, zc_tr, zc_va, pw_c, cb_c, m15_tr, m15_va))

    orphan_mask = s_max_pam < 0.50
    hit_orph = va_hit_mask & orphan_mask

    def report_candidate(label, delta_full, weights=(0.0, 0.15, 0.30, 0.50, 0.80, 1.20), is_abs=False):
        oof_f39 = np.zeros_like(y_va, dtype=bool)
        oof_s1 = np.zeros_like(y_va, dtype=bool)
        oof_z = np.zeros((len(y_va), 39), dtype=np.float64)
        sel_w = []
        for tr, va, _, _, zc_tr, zc_va, pw_c, cb_c, m15_tr, m15_va in fold_cache:
            tr_hit = tr & va_hit_mask
            src_tr = delta_full[tr].copy()
            src_va = delta_full[va].copy()
            if is_abs:
                # Calibrate raw MLP logits strictly on matched rows inside fold tr
                a_d, b0_d, b1_d = fit_prior_aware_bce(delta_full[tr_hit], y_va[tr_hit].astype(np.float32), logw39)
                src_tr = a_d * src_tr + b0_d - b1_d * logw39[None, :]
                src_va = a_d * src_va + b0_d - b1_d * logw39[None, :]

            best_w, best_j = 0.0, -1.0
            for w in weights:
                if is_abs:
                    z_tr_hit = (1.0 - w) * zc_tr[va_hit_mask[tr]] + w * src_tr[va_hit_mask[tr]]
                else:
                    z_tr_hit = zc_tr[va_hit_mask[tr]] + w * src_tr[va_hit_mask[tr]]
                j = sample_jaccard(y_va[tr_hit], expected_jaccard_decode(sigmoid(z_tr_hit), 8, mutex39, pair39, pw_c, cb_c))
                if j > best_j:
                    best_j, best_w = j, w
            sel_w.append(best_w)
            if is_abs:
                z_tr = np.where(va_hit_mask[tr][:, None], (1.0 - best_w) * zc_tr + best_w * src_tr, zc_tr)
                z_va = np.where(va_hit_mask[va][:, None], (1.0 - best_w) * zc_va + best_w * src_va, zc_va)
            else:
                z_tr = zc_tr + best_w * src_tr
                z_va = zc_va + best_w * src_va
            oof_z[va] = z_va
            oof_f39[va] = expected_jaccard_decode(sigmoid(z_va), 8, mutex39, pair39, pw_c, cb_c)

            d15_tr = m15_tr - mutex_implied_axis_logits(z_tr, proj39, labels39)
            d15_va = m15_va - mutex_implied_axis_logits(z_va, proj39, labels39)
            best_g1, best_j1 = 0.0, -1.0
            for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                j = sample_jaccard(y_va[tr], s1_axis_pot_decode(z_tr, d15_tr, proj39, 8, mutex39, pair39, pw_c, cb_c, gs1))
                if j > best_j1:
                    best_j1, best_g1 = j, gs1
            oof_s1[va] = s1_axis_pot_decode(z_va, d15_va, proj39, 8, mutex39, pair39, pw_c, cb_c, best_g1)

        m_f0 = sample_jaccard(y_va[va_hit_mask], oof_champ_s1[va_hit_mask])
        m_f1 = sample_jaccard(y_va[va_hit_mask], oof_s1[va_hit_mask])
        o_f0 = sample_jaccard(y_va[hit_orph], oof_champ_s1[hit_orph])
        o_f1 = sample_jaccard(y_va[hit_orph], oof_s1[hit_orph])
        ma, tl, mi, t1 = eval_ranking(y_va, sigmoid(oof_z), tail_mask)
        print(f"  [{label}] fold_w={sel_w} | Matched-1835 S1={m_f1:.2f}% ({m_f1-m_f0:+.2f}) | Hit<0.5 S1={o_f1:.2f}% ({o_f1-o_f0:+.2f}) | FullRank Ma={ma:.2f}% Mi={mi:.2f}%", flush=True)
        print_row(f"  {label} [fine39]", y_va, oof_f39, cl_va, labels39, s_max_pam, d_va)
        print_row(f"  {label} [+S1]", y_va, oof_s1, cl_va, labels39, s_max_pam, d_va)

    m_base = sample_jaccard(y_va[va_hit_mask], oof_champ_s1[va_hit_mask])
    o_base = sample_jaccard(y_va[hit_orph], oof_champ_s1[hit_orph])
    ma0, tl0, mi0, t10 = eval_ranking(y_va, sigmoid(oof_champ_z), tail_mask)
    print(f"  [Baseline Champion] Matched-1835 S1={m_base:.2f}% | Hit<0.5 S1={o_base:.2f}% | FullRank Ma={ma0:.2f}% Mi={mi0:.2f}%")
    print_row("0. Champion [fine39]", y_va, oof_champ_f39, cl_va, labels39, s_max_pam, d_va)
    print_row("0. Champion [+S1]", y_va, oof_champ_s1, cl_va, labels39, s_max_pam, d_va)

    report_candidate("A. Ridge Pre-Iso Delta", delta_ridge, weights=(0.0, 0.3, 0.6, 1.0, 1.5, 2.0))
    report_candidate("B. MLP Pre-Iso Delta", delta_mlp_pre_vs_iso, weights=(0.0, 0.15, 0.30, 0.50, 0.80))
    report_candidate("C. MLP [Iso,Pre-Iso] Delta", delta_mlp_cat_vs_iso, weights=(0.0, 0.20, 0.40, 0.65, 1.0))
    report_candidate("D. MLP Pre Blend (abs)", z_mlp_pre_full, weights=(0.0, 0.10, 0.18, 0.26, 0.35), is_abs=True)
    print(f"[Total elapsed] {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
