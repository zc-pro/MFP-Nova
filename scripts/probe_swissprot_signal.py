"""Fast-Kill GPU Probe (Gate 2): Natural Precursor Flanking Context vs Isolated Peptide in ESMC-600M (L12+L22).

Runs in `esmc_extract` env on 1 idle GPU (~45s total, zero model training, zero Test access).
1. Extracts ESMC-600M L12+L22 LayerNorm'd 5-stat pooled embeddings [5760D] for the 10,108 matched
   Train (8,273) + Val (1,835) rows in runs/_cache/v2_swissprot_precursors.npz:
   - Isolated peptide (no flanking residues)
   - Natural Swiss-Prot precursor context (window up to +-64 aa, pooling ONLY mature span [pep_start:pep_end])
2. Evaluates strictly on matched Train 5-fold GroupKFold Ridge CV AND matched Train -> Val Ridge:
   - Overall, Tail-18 classes, and <0.50 low-homology orphans.
"""

import argparse
import os
import time
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from mfp_nova.data import PeptideData
from probe_esmc_train_cv import _pool_ln_5stat, verify_esmc_contract

# 0-based indices for L12 and L22 in ESMC-600M hidden_states
L12_IDX, L22_IDX = 11, 21


@torch.inference_mode()
def extract_paired_5stat(model, tok, device, iso_seqs, win_seqs, pep_starts, pep_ends, batch_size=64):
    """Extract L12+L22 5-stat embeddings for isolated peptides and mature spans inside precursor windows."""
    n = len(iso_seqs)
    dim = 1152
    stat_dim = 5 * dim
    x_iso = np.zeros((n, stat_dim), dtype=np.float16)
    x_pre = np.zeros((n, stat_dim), dtype=np.float16)
    t0 = time.time()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_iso = iso_seqs[start:end]
        ids_i = tok(b_iso, padding=True, return_tensors="pt")["input_ids"].to(device)
        out_i = model(sequence_tokens=ids_i, sequence_id=(ids_i != tok.pad_token_id))
        hs_i = out_i.hidden_states
        for j, s in enumerate(b_iso):
            L = len(s)
            l12 = F.layer_norm(hs_i[L12_IDX, j, 1 : 1 + L].float(), (dim,))
            l22 = F.layer_norm(hs_i[L22_IDX, j, 1 : 1 + L].float(), (dim,))
            x_iso[start + j] = _pool_ln_5stat(0.5 * (l12 + l22), L)

        b_win = win_seqs[start:end]
        ids_w = tok(b_win, padding=True, return_tensors="pt")["input_ids"].to(device)
        out_w = model(sequence_tokens=ids_w, sequence_id=(ids_w != tok.pad_token_id))
        hs_w = out_w.hidden_states
        for j in range(end - start):
            st = int(pep_starts[start + j])
            ed = int(pep_ends[start + j])
            L = ed - st
            # BOS token at index 0 -> mature peptide resides at [1 + st : 1 + ed]
            l12 = F.layer_norm(hs_w[L12_IDX, j, 1 + st : 1 + ed].float(), (dim,))
            l22 = F.layer_norm(hs_w[L22_IDX, j, 1 + st : 1 + ed].float(), (dim,))
            x_pre[start + j] = _pool_ln_5stat(0.5 * (l12 + l22), L)

        if (start // batch_size) % 30 == 0 or end == n:
            print(f"  [Extract] {end}/{n} ({time.time() - t0:.1f}s)", flush=True)
    return x_iso, x_pre


def eval_scores(y_true, scores, tail_mask, row_mask=None):
    yb = y_true[row_mask] if row_mask is not None else y_true
    sc = scores[row_mask] if row_mask is not None else scores
    aps = np.array([average_precision_score(yb[:, c], sc[:, c]) if yb[:, c].any() else np.nan for c in range(yb.shape[1])])
    macro = float(np.nanmean(aps)) * 100.0
    tail = float(np.nanmean(aps[tail_mask])) * 100.0
    micro = float(average_precision_score(yb.ravel(), sc.ravel())) * 100.0
    top1 = float(yb[np.arange(len(yb)), sc.argmax(axis=1)].mean()) * 100.0
    return macro, tail, micro, top1


def ridge_cv_and_val(x_tr, y_tr, cl_tr, x_va, y_va, tail_mask, alphas=(300.0, 1000.0, 3000.0, 10000.0), device="cuda:0"):
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    gkf = GroupKFold(n_splits=5)
    n, d = x_tr.shape
    c = y_tr.shape[1]
    oof = {a: np.zeros((n, c), dtype=np.float32) for a in alphas}
    Y_t = torch.from_numpy(y_tr.astype(np.float32))
    eye = torch.eye(d, device=dev, dtype=torch.float32)

    for tr, va in gkf.split(x_tr, y_tr, cl_tr):
        xt = torch.from_numpy(x_tr[tr].astype(np.float32)).to(dev)
        xv = torch.from_numpy(x_tr[va].astype(np.float32)).to(dev)
        mu = xt.mean(dim=0, keepdim=True)
        sd = xt.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        xt, xv = (xt - mu) / sd, (xv - mu) / sd
        yt = Y_t[tr].to(dev)
        ym = yt.mean(dim=0, keepdim=True)
        xtx, xty = xt.T @ xt, xt.T @ (yt - ym)
        for a in alphas:
            w = torch.linalg.solve(xtx + a * eye, xty)
            oof[a][va] = (xv @ w + ym).cpu().numpy()

    yb_tr = y_tr > 0.5
    best_a = max(alphas, key=lambda a: eval_scores(yb_tr, oof[a], tail_mask)[0])
    oof_best = oof[best_a]

    # Fit on full matched Train -> predict matched Val
    xt_all = torch.from_numpy(x_tr.astype(np.float32)).to(dev)
    xv_all = torch.from_numpy(x_va.astype(np.float32)).to(dev)
    mu = xt_all.mean(dim=0, keepdim=True)
    sd = xt_all.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
    xt_all, xv_all = (xt_all - mu) / sd, (xv_all - mu) / sd
    yt_all = Y_t.to(dev)
    ym_all = yt_all.mean(dim=0, keepdim=True)
    w_all = torch.linalg.solve(xt_all.T @ xt_all + best_a * eye, xt_all.T @ (yt_all - ym_all))
    val_pred = (xv_all @ w_all + ym_all).cpu().numpy()
    return best_a, oof_best, val_pred


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/therapeutic_2025_v2")
    parser.add_argument("--precursor-npz", default="runs/_cache/v2_swissprot_precursors.npz")
    parser.add_argument("--sw-cache", default="runs/_cache/v2_val_train_sw_top64.npz")
    parser.add_argument("--feat-cache", default="runs/_cache/v2_swissprot_esmc_l12_22_5stat.npz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    pz = np.load(args.precursor_npz, allow_pickle=True)
    rids = pz["row_id"].astype(np.int64)
    is_val = pz["is_val"].astype(bool)
    win_seqs = [str(s) for s in pz["window_seq"]]
    pep_st = pz["pep_start"].astype(np.int32)
    pep_ed = pz["pep_end"].astype(np.int32)
    iso_seqs = [w[s:e] for w, s, e in zip(win_seqs, pep_st, pep_ed)]

    f39 = PeptideData(args.data_root, "fine39")
    pos_map = {int(r): i for i, r in enumerate(f39.rows)}
    ds_idx = np.array([pos_map[int(r)] for r in rids], dtype=np.int64)
    for k, i in enumerate(ds_idx):
        if iso_seqs[k] != str(f39.sequences[i]).strip().upper():
            raise ValueError(f"Sequence mismatch at row_id={rids[k]}")

    feat_path = Path(args.feat_cache)
    if feat_path.exists():
        print(f"[Cache] Loading {feat_path}", flush=True)
        fz = np.load(feat_path, allow_pickle=False)
        if not np.array_equal(fz["row_id"], rids):
            raise ValueError("Feature cache row_id mismatch")
        x_iso, x_pre = fz["x_iso"], fz["x_pre"]
    else:
        from esm.models.esmc import ESMC
        device = torch.device(args.device)
        model = ESMC.from_pretrained("esmc_600m").float().to(device).eval()
        tok = model.tokenizer
        verify_esmc_contract(model, tok, device)
        print(f"[Extract] Paired ESMC-600M (L12+L22) for {len(rids):,} matched peptides...", flush=True)
        x_iso, x_pre = extract_paired_5stat(model, tok, device, iso_seqs, win_seqs, pep_st, pep_ed, args.batch_size)
        np.savez_compressed(feat_path, row_id=rids, is_val=is_val, x_iso=x_iso, x_pre=x_pre)
        print(f"[Saved] {feat_path} ({feat_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    tr_mask = ~is_val
    va_mask = is_val
    y_all = f39.y[ds_idx].astype(np.float32)
    cl_all = np.asarray(f39.clusters[ds_idx], dtype=np.int64)
    y_tr, cl_tr = y_all[tr_mask], cl_all[tr_mask]
    y_va = y_all[va_mask] > 0.5
    tail_mask = f39.y[f39.indices("train")].sum(axis=0) < 200

    # Orphan (<0.50) & similarity mask on matched Val rows
    orphan_va, mid_va = None, None
    sw_p = Path(args.sw_cache)
    if sw_p.exists():
        swz = np.load(sw_p, allow_pickle=False)
        sw_pos = {int(r): i for i, r in enumerate(swz["rid_va"])}
        s_max = np.array([swz["pam_sym_sc"][sw_pos[int(r)], 0] for r in rids[va_mask]], dtype=np.float32)
        orphan_va = s_max < 0.50
        mid_va = (s_max >= 0.50) & (s_max < 0.70)

    print(f"\n=== Swiss-Prot Precursor Context vs Isolated ESMC-600M (L12+L22) [Train={tr_mask.sum()}, Val={va_mask.sum()}] ===")
    x_tr_iso, x_va_iso = x_iso[tr_mask].astype(np.float32), x_iso[va_mask].astype(np.float32)
    x_tr_pre, x_va_pre = x_pre[tr_mask].astype(np.float32), x_pre[va_mask].astype(np.float32)
    x_tr_mix, x_va_mix = 0.5 * (x_tr_iso + x_tr_pre), 0.5 * (x_va_iso + x_va_pre)

    preds = {}
    for name, xt, xv in [
        ("1. Isolated Peptide", x_tr_iso, x_va_iso),
        ("2. Precursor Context", x_tr_pre, x_va_pre),
        ("3. 0.5*Iso + 0.5*Pre (feat)", x_tr_mix, x_va_mix),
    ]:
        a, oof_tr, vp = ridge_cv_and_val(xt, y_tr, cl_tr, xv, y_va, tail_mask, device=args.device)
        preds[name] = (oof_tr, vp)
        tr_ma, tr_tl, tr_mi, tr_t1 = eval_scores(y_tr > 0.5, oof_tr, tail_mask)
        va_ma, va_tl, va_mi, va_t1 = eval_scores(y_va, vp, tail_mask)
        extra = ""
        if orphan_va is not None:
            o_ma, _, o_mi, o_t1 = eval_scores(y_va, vp, tail_mask, orphan_va)
            extra = f" | Val<0.5: MiAP={o_mi:5.2f}% Top1={o_t1:5.2f}%"
        print(f"  {name:27s} (a={a:5g}) | TrCV: Ma={tr_ma:5.2f}% Tl={tr_tl:5.2f}% Mi={tr_mi:5.2f}% | "
              f"Val: Ma={va_ma:5.2f}% Tl={va_tl:5.2f}% Mi={va_mi:5.2f}% Top1={va_t1:5.2f}%{extra}", flush=True)

    # Also test score-space blend (alpha * Isolated + (1-alpha) * Precursor)
    o_i, v_i = preds["1. Isolated Peptide"]
    o_p, v_p = preds["2. Precursor Context"]
    for w in (0.25, 0.50, 0.75):
        o_b = (1.0 - w) * o_i + w * o_p
        v_b = (1.0 - w) * v_i + w * v_p
        tr_ma, tr_tl, tr_mi, _ = eval_scores(y_tr > 0.5, o_b, tail_mask)
        va_ma, va_tl, va_mi, va_t1 = eval_scores(y_va, v_b, tail_mask)
        extra = ""
        if orphan_va is not None:
            _, _, o_mi, o_t1 = eval_scores(y_va, v_b, tail_mask, orphan_va)
            extra = f" | Val<0.5: MiAP={o_mi:5.2f}% Top1={o_t1:5.2f}%"
        print(f"  ScoreBlend (w_pre={w:.2f})        | TrCV: Ma={tr_ma:5.2f}% Tl={tr_tl:5.2f}% Mi={tr_mi:5.2f}% | "
              f"Val: Ma={va_ma:5.2f}% Tl={va_tl:5.2f}% Mi={va_mi:5.2f}% Top1={va_t1:5.2f}%{extra}", flush=True)


if __name__ == "__main__":
    main()
