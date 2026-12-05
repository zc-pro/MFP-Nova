"""ESMC-600M Train-only 5-fold Cluster-CV layer selection & ragged fp16 cache exporter.

Runs in isolated `esmc_extract` env:
1. `probe-layers`: extracts per-residue LayerNorm'd 5-stat pooled features for candidate layers
   (L12, L15, L18, L20, L22, L26, L30, L34, L36, emb) on v2 fine39 Train (39,455) and evaluates
   5-fold GroupKFold Ridge CV (including balanced blends).
2. `export`: extracts winning layer (or equal-weight LN blend, e.g. 'L18', 'emb', 'L18+emb') into
   standard MFP-Nova ragged fp16 cache (`residues.npy`, `offsets.npy`, `row_ids.npy`, ...).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from mfp_nova.data import PeptideData

# 0-based indices into ESMC hidden_states [36, B, W, 1152]
CANDIDATE_HS_INDICES = (11, 14, 17, 19, 21, 25, 29, 33, 35)
LAYER_NAMES = [f"L{idx + 1}" for idx in CANDIDATE_HS_INDICES] + ["emb"]


def _pool_ln_5stat(seq_tensor, seq_len):
    """Apply per-residue LayerNorm (matching DualPathMFP) then 5-stat pool [5*D] float16."""
    x = F.layer_norm(seq_tensor[:seq_len].float(), (seq_tensor.shape[-1],))
    mean = x.mean(dim=0)
    mx = x.max(dim=0).values
    std = x.var(dim=0, unbiased=False).add_(1e-6).sqrt()
    n3 = x[: min(3, seq_len)].mean(dim=0)
    c3 = x[max(0, seq_len - 3) :].mean(dim=0)
    return torch.cat([mean, mx, std, n3, c3], dim=0).to(torch.float16).cpu().numpy()


def verify_esmc_contract(model, tok, device):
    """Check sequence_id padding invariance."""
    s_short, s_long = "ACDEFGHIK", "KWKLFKKIGAVLKVLTTGLPALIS"
    b1 = tok([s_short], padding=True, return_tensors="pt")["input_ids"].to(device)
    b2 = tok([s_short, s_long], padding=True, return_tensors="pt")["input_ids"].to(device)
    with torch.inference_mode():
        o1 = model(sequence_tokens=b1, sequence_id=(b1 != tok.pad_token_id)).embeddings[0, 1 : 1 + len(s_short)]
        o2 = model(sequence_tokens=b2, sequence_id=(b2 != tok.pad_token_id)).embeddings[0, 1 : 1 + len(s_short)]
    diff = float((o1 - o2).abs().max().item())
    print(f"[Verify] padding diff with sequence_id: {diff:.2e}", flush=True)
    if diff > 1e-3:
        raise RuntimeError(f"ESMC sequence_id padding mismatch: {diff}")


def _ridge_5fold_cv(X, Y, groups, alphas=(300.0, 1000.0, 3000.0, 10000.0, 30000.0), use_gpu=True):
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    gkf = GroupKFold(n_splits=5)
    n, d = X.shape
    c = Y.shape[1]
    oof = {a: np.zeros((n, c), dtype=np.float32) for a in alphas}
    Y_t = torch.from_numpy(Y.astype(np.float32))
    eye = torch.eye(d, device=device, dtype=torch.float32)

    for tr, va in gkf.split(X, Y, groups):
        xt = torch.from_numpy(X[tr].astype(np.float32)).to(device)
        xv = torch.from_numpy(X[va].astype(np.float32)).to(device)
        mu = xt.mean(dim=0, keepdim=True)
        sd = xt.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-4)
        xt = (xt - mu) / sd
        xv = (xv - mu) / sd
        yt = Y_t[tr].to(device)
        ym = yt.mean(dim=0, keepdim=True)
        xtx = xt.T @ xt
        xty = xt.T @ (yt - ym)
        for a in alphas:
            w = torch.linalg.solve(xtx + a * eye, xty)
            oof[a][va] = (xv @ w + ym).cpu().numpy()

    yb = Y > 0.5
    best_ma, best_a = -1.0, None
    for a in alphas:
        sc = oof[a]
        ma = float(np.mean([average_precision_score(yb[:, j], sc[:, j]) for j in range(c)])) * 100.0
        if ma > best_ma:
            best_ma, best_a = ma, a
    sc = oof[best_a]
    mi = float(average_precision_score(yb.ravel(), sc.ravel())) * 100.0
    t1 = float(yb[np.arange(n), sc.argmax(axis=1)].mean()) * 100.0
    return best_ma, mi, t1, best_a


@torch.inference_mode()
def probe_layers(args):
    from esm.models.esmc import ESMC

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
    stat_dim = 5 * dim

    # Blend pairs evaluated on properly per-residue LayerNorm'd features
    blend_pairs = [("L18", "emb"), ("L20", "emb"), ("L22", "emb"), ("L26", "emb"), ("L18", "L36"), ("L22", "L36")]
    all_specs = LAYER_NAMES + [f"{a}+{b}" for a, b in blend_pairs]
    name_to_pos = {nm: i for i, nm in enumerate(LAYER_NAMES)}

    out_dir = Path(args.tmp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mm_path = out_dir / "esmc_ln_5stat.npy"
    mm = np.lib.format.open_memmap(mm_path, mode="w+", dtype=np.float16, shape=(n, len(all_specs), stat_dim))

    t0 = time.time()
    bs = args.batch_size
    for start in range(0, n, bs):
        end = min(start + bs, n)
        batch_seqs = seqs[start:end]
        ids = tok(batch_seqs, padding=True, return_tensors="pt")["input_ids"].to(device)
        out = model(sequence_tokens=ids, sequence_id=(ids != tok.pad_token_id))
        hs, emb = out.hidden_states, out.embeddings
        for j, s in enumerate(batch_seqs):
            L = len(s)
            ln_cache = {}
            for li, hs_idx in enumerate(CANDIDATE_HS_INDICES):
                nm = LAYER_NAMES[li]
                x_ln = F.layer_norm(hs[hs_idx, j, 1 : 1 + L].float(), (dim,))
                ln_cache[nm] = x_ln
                mm[start + j, li] = _pool_ln_5stat(x_ln, L)
            x_emb = F.layer_norm(emb[j, 1 : 1 + L].float(), (dim,))
            ln_cache["emb"] = x_emb
            mm[start + j, len(CANDIDATE_HS_INDICES)] = _pool_ln_5stat(x_emb, L)
            for bi, (a, b) in enumerate(blend_pairs):
                mix = 0.5 * (ln_cache[a] + ln_cache[b])
                mm[start + j, len(LAYER_NAMES) + bi] = _pool_ln_5stat(mix, L)
        if (start // bs) % 50 == 0 or end == n:
            print(f"[Extract LN] {end}/{n} ({time.time() - t0:.1f}s)", flush=True)
    mm.flush()

    print("\n=== ESMC-600M LayerNorm-Calibrated Layer Selection (v2 Train 5-Fold GroupKFold) ===", flush=True)
    for si, spec in enumerate(all_specs):
        X = np.array(mm[:, si, :], dtype=np.float32)
        ma, mi, t1, al = _ridge_5fold_cv(X, y_tr, cl_tr, use_gpu=True)
        print(f"  {spec:9s} | Macro-AP={ma:6.3f}% | Micro-AP={mi:6.3f}% | Top1={t1:6.3f}% | alpha={al:g}", flush=True)

    del mm
    mm_path.unlink(missing_ok=True)
    try:
        out_dir.rmdir()
    except OSError:
        pass


def _parse_layer_spec(spec):
    """Parse layer spec like 'emb', 'L18', or 'L18+emb' into list of ('hs', idx) or ('emb', None)."""
    parts = [p.strip() for p in spec.split("+") if p.strip()]
    parsed = []
    for p in parts:
        if p == "emb":
            parsed.append(("emb", None))
        elif p.startswith("L") and p[1:].isdigit():
            idx = int(p[1:]) - 1
            if not 0 <= idx < 36:
                raise ValueError(f"Layer out of range 1..36: {p}")
            parsed.append(("hs", idx))
        else:
            raise ValueError(f"Unsupported ESMC layer token '{p}'; expected 'emb' or 'L1'..'L36'")
    return parsed


@torch.inference_mode()
def export_cache(args):
    from esm.models.esmc import ESMC

    parsed = _parse_layer_spec(args.layer_spec)
    device = torch.device(args.device)
    model = ESMC.from_pretrained("esmc_600m").float().to(device).eval()
    tok = model.tokenizer
    verify_esmc_contract(model, tok, device)

    data = PeptideData(args.data_root, "fine39")
    dataset_date = json.loads((Path(args.data_root) / "manifest.json").read_text(encoding="utf-8"))["version_date"]
    dim = 1152

    for split in args.splits:
        selected = (data.splits == split) & data.available & ~data.augmented
        indices = np.flatnonzero(selected)
        root = Path(args.out_root) / split
        if (root / "metadata.json").exists():
            print(f"[Skip] {root} already complete", flush=True)
            continue
        root.mkdir(parents=True, exist_ok=True)
        lengths = np.array([len(s) for s in data.sequences[indices]])
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        values = np.lib.format.open_memmap(
            root / "residues.npy", mode="w+", dtype=np.float16, shape=(int(offsets[-1]), dim)
        )

        t0 = time.time()
        bs = args.batch_size
        for start in range(0, len(indices), bs):
            batch_idx = indices[start : start + bs]
            seqs = [str(s).upper() for s in data.sequences[batch_idx]]
            ids = tok(seqs, padding=True, return_tensors="pt")["input_ids"].to(device)
            out = model(sequence_tokens=ids, sequence_id=(ids != tok.pad_token_id))
            hs, emb = out.hidden_states, out.embeddings
            for j, s in enumerate(seqs):
                L = len(s)
                parts = []
                for kind, idx in parsed:
                    t_res = emb[j, 1 : 1 + L].float() if kind == "emb" else hs[idx, j, 1 : 1 + L].float()
                    parts.append(F.layer_norm(t_res, (dim,)))
                res_ln = sum(parts) / float(len(parts))
                values[offsets[start + j] : offsets[start + j + 1]] = res_ln.to(torch.float16).cpu().numpy()
            if (start // bs) % 50 == 0 or start + bs >= len(indices):
                print(f"[Export {split}] {min(start + bs, len(indices))}/{len(indices)} ({time.time() - t0:.1f}s)", flush=True)
        values.flush()
        np.save(root / "offsets.npy", offsets)
        np.save(root / "row_ids.npy", data.rows[indices])
        np.save(root / "ids.npy", data.ids[indices])
        np.save(root / "sequences.npy", data.sequences[indices])
        metadata = {
            "name": "EvolutionaryScale/esmc-600m-2024-12",
            "requested_revision": "main",
            "resolved_revision": "esmc_600m_2024_12_v0",
            "sequence_view": "uppercase_resolved_backbone",
            "esmc_layer_spec": args.layer_spec,
            "max_length": 80,
            "input_dim": dim,
            "extraction_dtype": "float32",
            "storage_dtype": "float16",
            "split": split,
            "rows": int(len(indices)),
            "dataset": dataset_date,
        }
        (root / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[Done] {root} ({offsets[-1]:,} residues)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp1 = sub.add_parser("probe-layers")
    sp1.add_argument("--data-root", default="data/therapeutic_2025_v2")
    sp1.add_argument("--tmp-dir", default="runs/_tmp_esmc_ln")
    sp1.add_argument("--device", default="cuda:0")
    sp1.add_argument("--batch-size", type=int, default=128)

    sp2 = sub.add_parser("export")
    sp2.add_argument("--data-root", default="data/therapeutic_2025_v2")
    sp2.add_argument("--layer-spec", required=True, help="e.g. L18, emb, or L18+emb")
    sp2.add_argument("--out-root", required=True, help="e.g. features/esmc_600m_l18")
    sp2.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    sp2.add_argument("--device", default="cuda:0")
    sp2.add_argument("--batch-size", type=int, default=128)

    args = p.parse_args()
    if args.cmd == "probe-layers":
        probe_layers(args)
    else:
        export_cache(args)


if __name__ == "__main__":
    main()
