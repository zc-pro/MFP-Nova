"""Step 1 Train-only 5-fold Cluster-CV probe for ESMC-600M on therapeutic_2025_v2.

Runs in isolated `esmc_extract` env without touching Val or Test:
1. Verifies ESMC padding invariance (sequence_id mask) & mask token behavior;
2. Extracts 5-stat pooled representations [mean, max, std, N3, C3] for 9 candidate layers
   (8 intermediate hidden states + final normed embeddings) on v2 fine39 Train (39,455);
3. Extracts D5 counterfactual shuffle residuals (K=8 deterministic shuffles on 5,000 Train rows);
4. Extracts B2 exact LORO surprise & entropy (4,000 Train rows);
5. Evaluates all probes via closed-form Ridge regression in 5-fold cluster-disjoint CV on Train.
"""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from mfp_nova.data import PeptideData
from mfp_nova.encoder import ALPHABET as AA_ORDER

# 0-based indices into ESMC hidden_states [36, B, W, 1152], corresponding to transformer blocks 18,22,26,29,31,33,35,36
CANDIDATE_HS_INDICES = (17, 21, 25, 28, 30, 32, 34, 35)


def _pool_5stat(seq_tensor, seq_len):
    """Pool [L, D] tensor into [5*D] float16: [mean, max, std, N3_mean, C3_mean]."""
    x = seq_tensor[:seq_len]
    mean = x.mean(dim=0)
    mx = x.max(dim=0).values
    std = x.var(dim=0, unbiased=False).add_(1e-6).sqrt()
    n3 = x[: min(3, seq_len)].mean(dim=0)
    c3 = x[max(0, seq_len - 3) :].mean(dim=0)
    return torch.cat([mean, mx, std, n3, c3], dim=0).to(torch.float16).cpu().numpy()


def _aac_dpc(sequences):
    """Compute normalized 20D AAC + 400D DPC features from uppercase sequences."""
    aa_idx = {a: i for i, a in enumerate(AA_ORDER)}
    n = len(sequences)
    aac = np.zeros((n, 20), dtype=np.float32)
    dpc = np.zeros((n, 400), dtype=np.float32)
    for row, seq in enumerate(sequences):
        s = seq.upper()
        L = len(s)
        idx = [aa_idx.get(ch, -1) for ch in s]
        for a in idx:
            if a >= 0:
                aac[row, a] += 1.0
        aac[row] /= max(L, 1)
        if L > 1:
            for a, b in zip(idx[:-1], idx[1:]):
                if a >= 0 and b >= 0:
                    dpc[row, a * 20 + b] += 1.0
            dpc[row] /= (L - 1)
    return aac, dpc


def _deterministic_shuffles(seq, k=8):
    """Generate K deterministic shuffles seeded by sha256(seq)."""
    seed = int.from_bytes(hashlib.sha256(seq.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    chars = list(seq)
    out = []
    for _ in range(k):
        perm = rng.permutation(len(chars))
        out.append("".join(chars[i] for i in perm))
    return out


def verify_esmc_contract(model, tok, device):
    """Check sequence_id padding invariance and special token positions."""
    s_short, s_long = "ACDEFGHIK", "KWKLFKKIGAVLKVLTTGLPALIS"
    b1 = tok([s_short], padding=True, return_tensors="pt")["input_ids"].to(device)
    b2 = tok([s_short, s_long], padding=True, return_tensors="pt")["input_ids"].to(device)
    m1 = b1 != tok.pad_token_id
    m2 = b2 != tok.pad_token_id
    with torch.inference_mode():
        o1 = model(sequence_tokens=b1, sequence_id=m1).embeddings[0, 1 : 1 + len(s_short)]
        o2_with_id = model(sequence_tokens=b2, sequence_id=m2).embeddings[0, 1 : 1 + len(s_short)]
        o2_no_id = model(sequence_tokens=b2, sequence_id=None).embeddings[0, 1 : 1 + len(s_short)]
    diff_with = float((o1 - o2_with_id).abs().max().item())
    diff_no = float((o1 - o2_no_id).abs().max().item())
    print(f"[Verify] padding diff with sequence_id: {diff_with:.2e} | without sequence_id: {diff_no:.2e}")
    print(f"[Verify] mask_token_id={tok.mask_token_id}, pad={tok.pad_token_id}, cls={tok.cls_token_id}, eos={tok.eos_token_id}")
    aa_ids = [tok.convert_tokens_to_ids(a) for a in AA_ORDER]
    if any(x is None or x == tok.unk_token_id for x in aa_ids) or tok.mask_token_id is None:
        raise RuntimeError(f"Invalid ESMC token IDs: mask={tok.mask_token_id}, aa={aa_ids}")
    if diff_with > 1e-3:
        raise RuntimeError(f"ESMC sequence_id padding mismatch too large: {diff_with}")


@torch.inference_mode()
def extract_all(args):
    from esm.models.esmc import ESMC

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model = ESMC.from_pretrained("esmc_600m").float().to(device).eval()
    tok = model.tokenizer
    verify_esmc_contract(model, tok, device)

    d = PeptideData(args.data_root, "fine39")
    tr_idx = d.indices("train")
    seqs = [str(s).upper() for s in d.sequences[tr_idx]]
    y_tr = d.y[tr_idx].astype(np.float32)
    cl_tr = np.asarray(d.clusters[tr_idx])
    n = len(seqs)
    dim = 1152
    stat_dim = 5 * dim  # 5760

    layer_names = [f"L{idx + 1}" for idx in CANDIDATE_HS_INDICES] + ["emb"]
    # Memmap [n, n_layers, 5760] float16 (~3.8 GiB temp)
    layer_mm_path = out_dir / "train_layers_5stat.npy"
    layer_mm = np.lib.format.open_memmap(
        layer_mm_path, mode="w+", dtype=np.float16, shape=(n, len(layer_names), stat_dim)
    )

    t0 = time.time()
    bs = args.batch_size
    for start in range(0, n, bs):
        end = min(start + bs, n)
        batch_seqs = seqs[start:end]
        ids = tok(batch_seqs, padding=True, return_tensors="pt")["input_ids"].to(device)
        seq_id = ids != tok.pad_token_id
        out = model(sequence_tokens=ids, sequence_id=seq_id)
        hs = out.hidden_states  # [36, B, W, D]
        emb = out.embeddings    # [B, W, D]
        for j, s in enumerate(batch_seqs):
            L = len(s)
            for li, hs_idx in enumerate(CANDIDATE_HS_INDICES):
                layer_mm[start + j, li] = _pool_5stat(hs[hs_idx, j, 1 : 1 + L], L)
            layer_mm[start + j, -1] = _pool_5stat(emb[j, 1 : 1 + L], L)
        if (start // bs) % 100 == 0 or end == n:
            print(f"[Layers] {end}/{n} ({time.time() - t0:.1f}s)", flush=True)
    layer_mm.flush()

    # Cluster-stratified deterministic subsample for D5 (5,000 rows, L>=6 & >=3 unique AAs)
    rng = np.random.default_rng(42)
    eligible_d5 = np.array([i for i, s in enumerate(seqs) if len(s) >= 6 and len(set(s)) >= 3], dtype=np.int64)
    d5_pick = np.sort(rng.choice(eligible_d5, size=min(args.d5_n, len(eligible_d5)), replace=False))
    d5_shuf = np.zeros((len(d5_pick), stat_dim), dtype=np.float16)
    t1 = time.time()
    for pos, idx in enumerate(d5_pick):
        shufs = _deterministic_shuffles(seqs[idx], k=args.d5_k)
        ids = tok(shufs, padding=True, return_tensors="pt")["input_ids"].to(device)
        out = model(sequence_tokens=ids, sequence_id=(ids != tok.pad_token_id))
        L = len(seqs[idx])
        vecs = torch.stack([
            torch.cat([
                out.embeddings[k, 1 : 1 + L].mean(0),
                out.embeddings[k, 1 : 1 + L].max(0).values,
                out.embeddings[k, 1 : 1 + L].var(0, unbiased=False).add_(1e-6).sqrt(),
                out.embeddings[k, 1 : 1 + min(3, L)].mean(0),
                out.embeddings[k, max(1, 1 + L - 3) : 1 + L].mean(0),
            ], dim=0)
            for k in range(args.d5_k)
        ], dim=0).mean(dim=0)
        d5_shuf[pos] = vecs.to(torch.float16).cpu().numpy()
        if (pos + 1) % 1000 == 0 or pos + 1 == len(d5_pick):
            print(f"[D5 Shuffle K={args.d5_k}] {pos + 1}/{len(d5_pick)} ({time.time() - t1:.1f}s)", flush=True)

    # B2 LORO surprise & entropy on 4,000 Train rows
    b2_pick = np.sort(rng.choice(np.arange(n), size=min(args.b2_n, n), replace=False))
    aa_tok_ids = torch.tensor([tok.convert_tokens_to_ids(a) for a in AA_ORDER], device=device, dtype=torch.long)
    aa_lookup = {a: i for i, a in enumerate(AA_ORDER)}
    mask_id = int(tok.mask_token_id)
    loro_feats = np.zeros((len(b2_pick), 13), dtype=np.float32)

    t2 = time.time()
    pending_ids, pending_meta = [], []
    def _flush_loro():
        if not pending_ids:
            return
        max_w = max(x.shape[0] for x in pending_ids)
        batch_t = torch.full((len(pending_ids), max_w), tok.pad_token_id, dtype=torch.long, device=device)
        for bi, t_row in enumerate(pending_ids):
            batch_t[bi, : t_row.shape[0]] = t_row
        out = model(sequence_tokens=batch_t, sequence_id=(batch_t != tok.pad_token_id))
        logits = out.sequence_logits  # [B, W, V]
        rows_b = torch.arange(len(pending_ids), device=device)
        pos_b = torch.tensor([m[1] for m in pending_meta], device=device, dtype=torch.long)
        aa_b = torch.tensor([m[2] for m in pending_meta], device=device, dtype=torch.long)
        sel_logits = logits[rows_b, pos_b][:, aa_tok_ids].float()  # [B, 20]
        logp = torch.log_softmax(sel_logits, dim=-1)
        probs = logp.exp()
        surp = -logp[rows_b, aa_b]
        ent = -(probs * logp).sum(dim=-1)
        for bi, (row_out, p_idx, _) in enumerate(pending_meta):
            res_idx = p_idx - 1
            loro_store[row_out][0].append((res_idx, float(surp[bi].item()), float(ent[bi].item())))
        pending_ids.clear()
        pending_meta.clear()

    loro_store = [[] for _ in range(len(b2_pick))]
    for item in loro_store:
        item.append([])
    for bi, idx in enumerate(b2_pick):
        s = seqs[idx]
        base_ids = tok([s], return_tensors="pt")["input_ids"][0]
        for pos_r, ch in enumerate(s):
            if ch not in aa_lookup:
                continue
            masked = base_ids.clone()
            masked[1 + pos_r] = mask_id
            pending_ids.append(masked)
            pending_meta.append((bi, 1 + pos_r, aa_lookup[ch]))
            if len(pending_ids) >= args.loro_batch:
                _flush_loro()
    _flush_loro()

    for bi, idx in enumerate(b2_pick):
        L = len(seqs[idx])
        triples = sorted(loro_store[bi][0], key=lambda t: t[0])
        s_vec = np.array([t[1] for t in triples], dtype=np.float32) if triples else np.zeros(1, dtype=np.float32)
        h_vec = np.array([t[2] for t in triples], dtype=np.float32) if triples else np.zeros(1, dtype=np.float32)
        loro_feats[bi] = np.array([
            s_vec.mean(), s_vec.std(), s_vec.min(), s_vec.max(),
            s_vec[: min(3, len(s_vec))].mean(), s_vec[max(0, len(s_vec) - 3) :].mean(),
            h_vec.mean(), h_vec.std(), h_vec.min(), h_vec.max(),
            h_vec[: min(3, len(h_vec))].mean(), h_vec[max(0, len(h_vec) - 3) :].mean(),
            np.log1p(L),
        ], dtype=np.float32)
    print(f"[B2 LORO] {len(b2_pick)} rows done in {time.time() - t2:.1f}s", flush=True)

    np.savez(
        out_dir / "probe_aux.npz",
        layer_names=np.array(layer_names),
        y_tr=y_tr,
        cl_tr=cl_tr,
        d5_pick=d5_pick,
        d5_shuf=d5_shuf,
        b2_pick=b2_pick,
        loro_feats=loro_feats,
    )
    print(f"Saved probe tensors to {out_dir}")


def _ridge_5fold_cv(X, Y, groups, alphas=(30.0, 100.0, 300.0, 1000.0), use_gpu=False):
    """Fast 5-fold GroupKFold Ridge probe returning OOF Macro-AP, Micro-AP, and Top-1%."""
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    gkf = GroupKFold(n_splits=5)
    n, d = X.shape
    c = Y.shape[1]
    oof_scores = {a: np.zeros((n, c), dtype=np.float32) for a in alphas}
    Y_t = torch.from_numpy(Y.astype(np.float32))

    for tr, va in gkf.split(X, Y, groups):
        x_tr = torch.from_numpy(X[tr].astype(np.float32)).to(device)
        x_va = torch.from_numpy(X[va].astype(np.float32)).to(device)
        mu = x_tr.mean(dim=0, keepdim=True)
        sd = x_tr.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        x_tr = (x_tr - mu) / sd
        x_va = (x_va - mu) / sd
        y_tr_t = Y_t[tr].to(device)
        y_mean = y_tr_t.mean(dim=0, keepdim=True)
        yc = y_tr_t - y_mean
        if d > x_tr.shape[0]:
            k_tr = x_tr @ x_tr.T
            k_va = x_va @ x_tr.T
            eye_n = torch.eye(x_tr.shape[0], device=device, dtype=torch.float32)
            for a in alphas:
                dual_w = torch.linalg.solve(k_tr + a * eye_n, yc)
                oof_scores[a][va] = (k_va @ dual_w + y_mean).cpu().numpy()
        else:
            xtx = x_tr.T @ x_tr
            xty = x_tr.T @ yc
            eye_d = torch.eye(d, device=device, dtype=torch.float32)
            for a in alphas:
                w = torch.linalg.solve(xtx + a * eye_d, xty)
                oof_scores[a][va] = (x_va @ w + y_mean).cpu().numpy()

    best_macro, best_res = -1.0, None
    y_bin = Y > 0.5
    pos_cols = [j for j in range(c) if y_bin[:, j].any()]
    for a in alphas:
        sc = oof_scores[a]
        macro_ap = float(np.mean([average_precision_score(y_bin[:, j], sc[:, j]) for j in pos_cols]))
        micro_ap = float(average_precision_score(y_bin.ravel(), sc.ravel()))
        top1 = float(y_bin[np.arange(n), sc.argmax(axis=1)].mean())
        if macro_ap > best_macro:
            best_macro = macro_ap
            best_res = (macro_ap * 100.0, micro_ap * 100.0, top1 * 100.0, a)
    return best_res


def evaluate_all(args):
    out_dir = Path(args.out_dir)
    aux = np.load(out_dir / "probe_aux.npz", allow_pickle=False)
    layer_names = aux["layer_names"].tolist()
    y_tr = aux["y_tr"]
    cl_tr = aux["cl_tr"]
    layers_mm = np.load(out_dir / "train_layers_5stat.npy", mmap_mode="r")
    use_gpu = not args.cpu and torch.cuda.is_available()

    print("=== [1] ESMC-600M Layer Selection (v2 Train 5-Fold GroupKFold, 5-stat Ridge) ===")
    best_idx, best_map = -1, -1.0
    for li, name in enumerate(layer_names):
        X = np.array(layers_mm[:, li, :], dtype=np.float32)
        map_pct, mip_pct, top1_pct, alpha = _ridge_5fold_cv(X, y_tr, cl_tr, use_gpu=use_gpu)
        print(f"  {name:6s} | Macro-AP={map_pct:6.3f}% | Micro-AP={mip_pct:6.3f}% | Top1={top1_pct:6.3f}% | alpha={alpha:g}")
        if map_pct > best_map:
            best_map, best_idx = map_pct, li

    # Also test 2-layer blends against best single layer & final emb
    for pair in (("L29", "emb"), ("L31", "emb"), ("L33", "emb"), ("L35", "emb")):
        i1, i2 = layer_names.index(pair[0]), layer_names.index(pair[1])
        X_mix = 0.5 * np.array(layers_mm[:, i1, :], dtype=np.float32) + 0.5 * np.array(layers_mm[:, i2, :], dtype=np.float32)
        map_pct, mip_pct, top1_pct, alpha = _ridge_5fold_cv(X_mix, y_tr, cl_tr, use_gpu=use_gpu)
        print(f"  {pair[0]}+{pair[1]:3s}| Macro-AP={map_pct:6.3f}% | Micro-AP={mip_pct:6.3f}% | Top1={top1_pct:6.3f}% | alpha={alpha:g}")

    d = PeptideData(args.data_root, "fine39")
    tr_idx = d.indices("train")
    seqs = [str(s).upper() for s in d.sequences[tr_idx]]
    aac, dpc = _aac_dpc(seqs)

    # D5 Kill-Switch
    d5_pick = aux["d5_pick"]
    d5_orig = np.array(layers_mm[d5_pick, -1, :], dtype=np.float32)
    d5_diff = d5_orig - aux["d5_shuf"].astype(np.float32)
    X_d5_base = np.concatenate([d5_orig, aac[d5_pick], dpc[d5_pick]], axis=1)
    X_d5_plus = np.concatenate([X_d5_base, d5_diff], axis=1)
    r_d5_b = _ridge_5fold_cv(X_d5_base, y_tr[d5_pick], cl_tr[d5_pick], alphas=(100.0, 300.0, 1000.0, 3000.0, 10000.0), use_gpu=use_gpu)
    r_d5_p = _ridge_5fold_cv(X_d5_plus, y_tr[d5_pick], cl_tr[d5_pick], alphas=(100.0, 300.0, 1000.0, 3000.0, 10000.0), use_gpu=use_gpu)
    print(f"\n=== [2] D5 Counterfactual Shuffle Probe (n={len(d5_pick)}, 5-Fold Train CV) ===")
    print(f"  [emb + AAC + DPC]        | Macro-AP={r_d5_b[0]:6.3f}% | Micro-AP={r_d5_b[1]:6.3f}% | Top1={r_d5_b[2]:6.3f}%")
    print(f"  [emb + AAC + DPC + dH]   | Macro-AP={r_d5_p[0]:6.3f}% | Micro-AP={r_d5_p[1]:6.3f}% | Top1={r_d5_p[2]:6.3f}%")

    # B2 LORO Kill-Switch
    b2_pick = aux["b2_pick"]
    b2_orig = np.array(layers_mm[b2_pick, -1, :], dtype=np.float32)
    loro = aux["loro_feats"]
    X_b2_base = np.concatenate([b2_orig, aac[b2_pick], loro[:, -1:]], axis=1)
    X_b2_plus = np.concatenate([b2_orig, aac[b2_pick], loro], axis=1)
    r_b2_b = _ridge_5fold_cv(X_b2_base, y_tr[b2_pick], cl_tr[b2_pick], alphas=(100.0, 300.0, 1000.0, 3000.0), use_gpu=use_gpu)
    r_b2_p = _ridge_5fold_cv(X_b2_plus, y_tr[b2_pick], cl_tr[b2_pick], alphas=(100.0, 300.0, 1000.0, 3000.0), use_gpu=use_gpu)
    print(f"\n=== [3] B2 Exact LORO Surprise & Entropy Probe (n={len(b2_pick)}, 5-Fold Train CV) ===")
    print(f"  [emb + AAC + logL]       | Macro-AP={r_b2_b[0]:6.3f}% | Micro-AP={r_b2_b[1]:6.3f}% | Top1={r_b2_b[2]:6.3f}%")
    print(f"  [emb + AAC + logL + LORO]| Macro-AP={r_b2_p[0]:6.3f}% | Micro-AP={r_b2_p[1]:6.3f}% | Top1={r_b2_p[2]:6.3f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("extract", "eval"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-root", default="data/therapeutic_2025_v2")
        sp.add_argument("--out-dir", default="/tmp/esmc_probe_v2")
        if name == "extract":
            sp.add_argument("--device", default="cuda:0")
            sp.add_argument("--batch-size", type=int, default=64)
            sp.add_argument("--loro-batch", type=int, default=128)
            sp.add_argument("--d5-n", type=int, default=5000)
            sp.add_argument("--d5-k", type=int, default=8)
            sp.add_argument("--b2-n", type=int, default=4000)
        else:
            sp.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.stage == "extract":
        extract_all(args)
    else:
        evaluate_all(args)


if __name__ == "__main__":
    main()
