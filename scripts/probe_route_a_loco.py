"""Route A (Stage 6): Strict Train-bank Task-Space LOCO Retrieval + Structured-EJ on single ESM2 student."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from mfp_nova.bio_taxonomy import granularity_mutex_matrix, partial_label_bio_eval
from mfp_nova.data import PeptideData
from mfp_nova.decisions import compute_train_pair_coupling, expected_jaccard_decode
from mfp_nova.models.dualpath_mfp import extract_stereo_cap_features
from mfp_nova.multimodal import MultimodalData, MultimodalPeptides, collate_multimodal, label_statistics
from mfp_nova.research import load_model, to_device, validate_cache
from probe_stage2b_offline import cluster_folds, fit_prior_aware_bce, logit, sample_jaccard, sigmoid
from probe_stage5_b0 import fit_pair_and_card_grid


def discover_b2_checkpoint(ckpt_name="best.pt"):
    hits = sorted(Path("runs").glob("stage5_b2_s42_*/dp5_b2_esm_lupi"))
    if not hits:
        return None
    p = hits[-1] / "model" / ckpt_name
    return p if p.exists() else None


def macro_ap(y_true, probs):
    """Exact macro-average precision matching research.py metrics."""
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    cols = y.sum(axis=0) > 0
    if not cols.any():
        return 0.0
    return float(average_precision_score(y[:, cols], p[:, cols], average="macro")) * 100.0


@torch.inference_mode()
def extract_split(model, checkpoint, data_root, split, device, batch_size=128, num_workers=4):
    cfg = checkpoint["config"]
    source = MultimodalData(
        data_root, checkpoint["track"], checkpoint["statistics"],
        sequence_only=False, sequence_chemistry=False,
        localize_terminals=checkpoint["statistics"].get("localized_terminal_chemistry", False),
    )
    dataset = MultimodalPeptides(
        source, cfg["data"]["features"], split,
        peptide_feature_root=cfg["data"].get("peptide_features"),
        sequence_only=False,
        orth_feature_root=cfg["data"].get("orth_features"),
    )
    validate_cache(dataset, cfg, checkpoint["encoder"])
    pin = device.type == "cuda" and num_workers > 0
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin, collate_fn=collate_multimodal,
    )

    captured = {}
    hook = None
    if hasattr(model, "path_a") and hasattr(model.path_a, "global_projection"):
        def _cap(_mod, _inp, out):
            captured["global_state"] = out.detach().float()
        hook = model.path_a.global_projection.register_forward_hook(_cap)

    buf = {k: [] for k in ("row_id", "y", "logits", "path_a_logits", "path_b_logits",
                           "vec_b", "vec_a", "vec_prost", "vec_prot", "stereo")}
    has_c = getattr(model, "path_c", None) is not None
    if has_c:
        buf["path_c_logits"] = []

    try:
        for batch in loader:
            buf["row_id"].append(batch["row_id"].numpy().astype(np.int64))
            buf["y"].append(batch["y"].numpy().astype(np.float32))
            moved = to_device(batch, device)
            st = extract_stereo_cap_features(moved)
            vlen = moved["mask"].sum(dim=1, keepdim=True).float() / 75.0
            buf["stereo"].append(torch.cat([st, vlen], dim=-1).cpu().numpy().astype(np.float32))

            out = model(moved)
            buf["logits"].append(out["logits"].detach().float().cpu().numpy().astype(np.float32))
            buf["path_a_logits"].append(out["path_a_logits"].detach().float().cpu().numpy().astype(np.float32))
            buf["path_b_logits"].append(out["path_b_logits"].detach().float().cpu().numpy().astype(np.float32))
            if has_c and "path_c_logits" in out:
                buf["path_c_logits"].append(out["path_c_logits"].detach().float().cpu().numpy().astype(np.float32))

            vec_b = out["path_b_latent_vec"].detach().float()
            buf["vec_b"].append(vec_b.cpu().numpy().astype(np.float16))
            if "global_state" in captured:
                buf["vec_a"].append(captured["global_state"].cpu().numpy().astype(np.float16))
            if getattr(model, "kd_prost_proj", None) is not None:
                buf["vec_prost"].append(model.kd_prost_proj(vec_b).detach().float().cpu().numpy().astype(np.float16))
            if getattr(model, "kd_prot_proj", None) is not None:
                buf["vec_prot"].append(model.kd_prot_proj(vec_b).detach().float().cpu().numpy().astype(np.float16))
    finally:
        if hook is not None:
            hook.remove()

    result = {k: np.concatenate(v, axis=0) for k, v in buf.items() if v}
    rows = result["row_id"]
    row_to_idx = {int(r): i for i, r in enumerate(source.data.rows)}
    src_idx = np.array([row_to_idx[int(r)] for r in rows], dtype=np.int64)
    result["cluster_id"] = source.data.clusters[src_idx].astype(np.int64)
    return result


def l2_normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-6)


def fit_zca_transform(x_tr, eps_ratio=0.05):
    """Fit centering + shrinkage ZCA strictly on Train embeddings."""
    x = np.asarray(x_tr, dtype=np.float64)
    mu = x.mean(axis=0, keepdims=True)
    xc = x - mu
    cov = (xc.T @ xc) / max(1, len(xc) - 1)
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 0.0)
    eps = eps_ratio * float(vals.mean())
    inv_sqrt = (vals + eps) ** -0.5
    w = (vecs * inv_sqrt[None, :]) @ vecs.T
    return mu.astype(np.float32), w.astype(np.float32)


def build_feature_spaces(tr, va):
    """Build 4 Train-only conditioned embedding spaces for task-space retrieval."""
    spaces = {}

    # 1. Pure L2 Path-B LUPI-distilled latent vector
    spaces["latent_b_l2"] = (l2_normalize(tr["vec_b"]), l2_normalize(va["vec_b"]))

    # 2. Shrinkage ZCA-whitened joint Path-A + Path-B (+ projected teacher latents if present)
    tr_parts = [l2_normalize(tr["vec_a"]), l2_normalize(tr["vec_b"])]
    va_parts = [l2_normalize(va["vec_a"]), l2_normalize(va["vec_b"])]
    for key in ("vec_prost", "vec_prot"):
        if key in tr:
            tr_parts.append(0.5 * l2_normalize(tr[key]))
            va_parts.append(0.5 * l2_normalize(va[key]))
    cat_tr = np.concatenate(tr_parts, axis=1)
    cat_va = np.concatenate(va_parts, axis=1)
    mu, w = fit_zca_transform(cat_tr, eps_ratio=0.05)
    spaces["dual_zca"] = (l2_normalize((cat_tr - mu) @ w), l2_normalize((cat_va - mu) @ w))

    # 3. Standardized 39-dim dual-branch functional logit profile + stereochemistry/length
    fp_tr = np.concatenate([tr["path_a_logits"], tr["path_b_logits"]], axis=1).astype(np.float32)
    fp_va = np.concatenate([va["path_a_logits"], va["path_b_logits"]], axis=1).astype(np.float32)
    fp_mu = fp_tr.mean(axis=0, keepdims=True)
    fp_sd = np.maximum(fp_tr.std(axis=0, keepdims=True), 1e-2)
    st_tr = tr["stereo"].astype(np.float32)
    st_va = va["stereo"].astype(np.float32)
    prof_tr = np.concatenate([(fp_tr - fp_mu) / fp_sd, 0.5 * st_tr], axis=1)
    prof_va = np.concatenate([(fp_va - fp_mu) / fp_sd, 0.5 * st_va], axis=1)
    spaces["func_profile"] = (l2_normalize(prof_tr), l2_normalize(prof_va))

    # 4. Hybrid: whitened dual latent + calibrated functional profile + stereo
    hyb_tr = np.concatenate([spaces["dual_zca"][0], 0.70 * spaces["func_profile"][0]], axis=1)
    hyb_va = np.concatenate([spaces["dual_zca"][1], 0.70 * spaces["func_profile"][1]], axis=1)
    spaces["hybrid_task"] = (l2_normalize(hyb_tr), l2_normalize(hyb_va))
    return spaces


@torch.inference_mode()
def topk_loco_neighbors(query_emb, bank_emb, query_clusters, bank_clusters, k_max=128, device="cpu", chunk_size=1024):
    """Exact cosine Top-K neighbor search with strict cluster_id isolation."""
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    q_t = torch.from_numpy(query_emb).to(dev)
    b_t = torch.from_numpy(bank_emb).to(dev)
    qc_t = torch.from_numpy(query_clusters.astype(np.int64)).to(dev)
    bc_t = torch.from_numpy(bank_clusters.astype(np.int64)).to(dev)

    n_q = len(query_emb)
    top_sim = np.empty((n_q, k_max), dtype=np.float32)
    top_idx = np.empty((n_q, k_max), dtype=np.int32)

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        sim = q_t[start:end] @ b_t.T
        same_cluster = qc_t[start:end, None] == bc_t[None, :]
        sim.masked_fill_(same_cluster, -1e9)
        vals, idx = torch.topk(sim, k=k_max, dim=1, largest=True, sorted=True)
        top_sim[start:end] = vals.cpu().numpy()
        top_idx[start:end] = idx.cpu().numpy().astype(np.int32)
    if (top_sim < -1e8).any():
        raise RuntimeError("LOCO neighbor search masked too many rows; reduce k_max")
    return top_sim, top_idx


def compute_knn_logits(top_sim, top_idx, bank_targets, train_prior, k=64, tau=0.06, prior_lambda=0.05):
    """Compute Dirichlet-shrunk kernel-weighted retrieval logits without Val access."""
    s = top_sim[:, :k].astype(np.float32)
    idx = top_idx[:, :k]
    s_centered = s - s[:, :1]
    w = np.exp(np.clip(s_centered / float(tau), -40.0, 0.0))
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-8)

    n_q = len(s)
    c = bank_targets.shape[1]
    probs = np.empty((n_q, c), dtype=np.float32)
    prior_term = float(prior_lambda) * train_prior[None, :]
    denom = 1.0 + float(prior_lambda)
    for start in range(0, n_q, 2048):
        end = min(start + 2048, n_q)
        y_nb = bank_targets[idx[start:end]]  # [B, k, C]
        p_nb = np.einsum("bk,bkc->bc", w[start:end], y_nb)
        probs[start:end] = (p_nb + prior_term) / denom
    return logit(probs), probs


def eval_5fold_fusion(z_model, z_ret, y_val, clusters_val, log_pos_w, labels, mutex, pair_mat,
                      w_grid=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35), top_m=8):
    """Strict 5-fold Cluster-CV on Val: fit calibration + optimal BCE fusion weight + Structured-EJ on 4 folds only."""
    folds = cluster_folds(clusters_val, k=5, seed=42)
    n, c = y_val.shape

    cal_model_oof = np.zeros((n, c), dtype=np.float32)
    cal_blend_oof = np.zeros((n, c), dtype=np.float32)
    pred_blend_oof = np.zeros((n, c), dtype=bool)
    fold_ws, fold_pc = [], []

    fixed_w_oof = {w: np.zeros((n, c), dtype=np.float32) for w in w_grid}

    for f in range(5):
        tr, va = folds != f, folds == f
        a_m, b0_m, b1_m = fit_prior_aware_bce(z_model[tr], y_val[tr].astype(np.float32), log_pos_w)
        zm_tr = a_m * z_model[tr] + b0_m - b1_m * log_pos_w[None, :]
        zm_va = a_m * z_model[va] + b0_m - b1_m * log_pos_w[None, :]
        cal_model_oof[va] = zm_va

        if z_ret is None:
            for w in w_grid:
                fixed_w_oof[w][va] = zm_va
            best_w = 0.0
            zb_tr, zb_va = zm_tr, zm_va
        else:
            a_r, b0_r, b1_r = fit_prior_aware_bce(z_ret[tr], y_val[tr].astype(np.float32), log_pos_w)
            zr_tr = a_r * z_ret[tr] + b0_r - b1_r * log_pos_w[None, :]
            zr_va = a_r * z_ret[va] + b0_r - b1_r * log_pos_w[None, :]

            best_w, best_bce = 0.0, float("inf")
            y_tr_t = torch.from_numpy(y_val[tr].astype(np.float32))
            for w in w_grid:
                cand_tr = (1.0 - w) * zm_tr + w * zr_tr
                fixed_w_oof[w][va] = (1.0 - w) * zm_va + w * zr_va
                bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(cand_tr), y_tr_t).item())
                if bce < best_bce:
                    best_bce = bce
                    best_w = w
            zb_tr = (1.0 - best_w) * zm_tr + best_w * zr_tr
            zb_va = (1.0 - best_w) * zm_va + best_w * zr_va

        cal_blend_oof[va] = zb_va
        fold_ws.append(best_w)
        pw, cb = fit_pair_and_card_grid(sigmoid(zb_tr), y_val[tr], mutex, pair_mat, top_m=top_m)
        fold_pc.append((pw, cb))
        pred_blend_oof[va] = expected_jaccard_decode(
            sigmoid(zb_va), top_m=top_m, mutex_matrix=mutex, pair_matrix=pair_mat, pair_weight=pw, card_bias=cb,
        )

    p_oof = sigmoid(cal_blend_oof)
    pred_ej = expected_jaccard_decode(p_oof, top_m=top_m, mutex_matrix=None)
    bio = partial_label_bio_eval(y_val, pred_blend_oof, labels)

    w_curve = {}
    for w in w_grid:
        pw_oof = sigmoid(fixed_w_oof[w])
        w_curve[str(w)] = {
            "macro_ap": round(macro_ap(y_val, pw_oof), 4),
            "ej_pct": round(sample_jaccard(y_val, expected_jaccard_decode(pw_oof, top_m=top_m)), 4),
        }

    return {
        "cv_weights": fold_ws,
        "macro_ap": round(macro_ap(y_val, p_oof), 4),
        "ej_pct": round(sample_jaccard(y_val, pred_ej), 4),
        "structured_ej_pct": round(sample_jaccard(y_val, pred_blend_oof), 4),
        "bio_axis_pct": round(float(bio["bio_axis_jaccard_pct"]), 4),
        "partial_label_pct": round(float(bio["partial_label_jaccard_pct"]), 4),
        "gran_zero": int(bio["granularity_only_zero_rows"]),
        "fold_pair_card": fold_pc,
        "w_curve": w_curve,
    }


def run_probe(tr, va, data_root, device="cpu", k_list=(32, 64, 128), tau_list=(0.04, 0.08, 0.15),
              lupi_bank_path=None, top_m=8):
    data = PeptideData(data_root, "fine39")
    labels = list(data.labels)
    tr_idx = data.indices("train")
    stats = label_statistics(data.y[tr_idx], data.clusters[tr_idx], labels)
    log_pos_w = np.log(np.maximum(np.asarray(stats["positive_weights"], dtype=np.float64), 1e-6))
    train_prior = np.clip(tr["y"].mean(axis=0), 1e-4, 1.0 - 1e-4).astype(np.float32)

    mutex = granularity_mutex_matrix(labels)
    pair_mat = compute_train_pair_coupling(data.y[tr_idx], mutex_matrix=mutex, smoothing=25.0, clip=4.0)

    y_val = va["y"] > 0.5
    z_model = va["logits"].astype(np.float32)
    base_res = eval_5fold_fusion(z_model, None, y_val, va["cluster_id"], log_pos_w, labels, mutex, pair_mat, top_m=top_m)
    print(f"\n[Baseline Parametric Model] MacroAP={base_res['macro_ap']:.4f}% | "
          f"EJ={base_res['ej_pct']:.4f}% | StructEJ={base_res['structured_ej_pct']:.4f}% | "
          f"BioAx={base_res['bio_axis_pct']:.2f}% | Partial={base_res['partial_label_pct']:.2f}% | GZ={base_res['gran_zero']}",
          flush=True)

    spaces = build_feature_spaces(tr, va)
    k_max = max(k_list)

    bank_variants = [("pure_y_train", tr["y"].astype(np.float32))]
    if lupi_bank_path is not None and Path(lupi_bank_path).exists():
        with np.load(lupi_bank_path, allow_pickle=False) as lp:
            lookup = {int(r): i for i, r in enumerate(lp["row_id"].astype(np.int64))}
            pos = np.array([lookup[int(r)] for r in tr["row_id"].astype(np.int64)], dtype=np.int64)
            t_probs = np.clip(lp["teacher_probs"][pos].astype(np.float32), 0.0, 0.85)
            # Keep observed y==1 exact; denoise unannotated y==0 using Train-only LUPI teacher consensus.
            y_lupi = np.where(tr["y"] > 0.5, 1.0, 0.5 * t_probs).astype(np.float32)
            bank_variants.append(("lupi_train_bank", y_lupi))

    report = {"baseline": base_res, "spaces": {}}
    best_per_space_va = {}

    for sp_name, (x_tr, x_va) in spaces.items():
        print(f"\n--- Space: {sp_name} (dim={x_tr.shape[1]}) ---", flush=True)
        tr_sim, tr_idx_nb = topk_loco_neighbors(x_tr, x_tr, tr["cluster_id"], tr["cluster_id"], k_max=k_max, device=device)
        va_sim, va_idx_nb = topk_loco_neighbors(x_va, x_tr, va["cluster_id"], tr["cluster_id"], k_max=k_max, device=device)
        report["spaces"][sp_name] = {}

        for bname, y_bank in bank_variants:
            best_loco_cfg = None
            best_loco_ap = -1.0
            for k in k_list:
                for tau in tau_list:
                    _, p_loco = compute_knn_logits(tr_sim, tr_idx_nb, y_bank, train_prior, k=k, tau=tau)
                    ap_loco = macro_ap(tr["y"] > 0.5, p_loco)
                    if ap_loco > best_loco_ap:
                        best_loco_ap = ap_loco
                        best_loco_cfg = (k, tau)

            k_opt, tau_opt = best_loco_cfg
            z_ret_va, p_ret_va = compute_knn_logits(va_sim, va_idx_nb, y_bank, train_prior, k=k_opt, tau=tau_opt)
            va_knn_ap = macro_ap(y_val, p_ret_va)
            res = eval_5fold_fusion(z_model, z_ret_va, y_val, va["cluster_id"], log_pos_w, labels, mutex, pair_mat, top_m=top_m)
            delta_st = res["structured_ej_pct"] - base_res["structured_ej_pct"]
            delta_ap = res["macro_ap"] - base_res["macro_ap"]
            print(f"  [{bname:15s}] Train-LOCO(K={k_opt},tau={tau_opt}) AP={best_loco_ap:.2f}% | "
                  f"kNN-Val AP={va_knn_ap:.2f}% -> Blend MacroAP={res['macro_ap']:.4f}% ({delta_ap:+.4f}) | "
                  f"EJ={res['ej_pct']:.4f}% | StructEJ={res['structured_ej_pct']:.4f}% ({delta_st:+.4f}pp) | "
                  f"w={res['cv_weights']} | BioAx={res['bio_axis_pct']:.2f}% GZ={res['gran_zero']}",
                  flush=True)
            report["spaces"][sp_name][bname] = {
                "selected_by_train_loco": {"k": k_opt, "tau": tau_opt, "train_loco_macro_ap": round(best_loco_ap, 4)},
                "knn_only_val_macro_ap": round(va_knn_ap, 4),
                **res,
            }
            if bname == "pure_y_train":
                best_per_space_va[sp_name] = z_ret_va

    # Test consensus retrieval across dual_zca + func_profile
    if "dual_zca" in best_per_space_va and "func_profile" in best_per_space_va:
        z_cons = 0.5 * (best_per_space_va["dual_zca"] + best_per_space_va["func_profile"])
        res_cons = eval_5fold_fusion(z_model, z_cons, y_val, va["cluster_id"], log_pos_w, labels, mutex, pair_mat, top_m=top_m)
        delta_st = res_cons["structured_ej_pct"] - base_res["structured_ej_pct"]
        print(f"\n[Consensus Pure-Y Bank: dual_zca + func_profile] Blend MacroAP={res_cons['macro_ap']:.4f}% | "
              f"EJ={res_cons['ej_pct']:.4f}% | StructEJ={res_cons['structured_ej_pct']:.4f}% ({delta_st:+.4f}pp) | "
              f"w={res_cons['cv_weights']} | BioAx={res_cons['bio_axis_pct']:.2f}% GZ={res_cons['gran_zero']}",
              flush=True)
        report["consensus_pure_y"] = res_cons

    return report


def main():
    parser = argparse.ArgumentParser(description="Route A: Stage 6 LOCO Task-Space Retrieval + Structured-EJ Probe")
    parser.add_argument("--checkpoint", help="DualPathMFP checkpoint (.pt); auto-discovers Stage 5 Step B2 best.pt")
    parser.add_argument("--cache", help="Optional pre-extracted task_space.npz to skip forward extraction")
    parser.add_argument("--data-root", default="data/therapeutic_2025")
    parser.add_argument("--lupi-bank", default=None, help="Optional Train-only LUPI teacher NPZ for bank denoising ablation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--top-m", type=int, default=8)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir or f"runs/route_a_loco_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    if args.cache:
        cache_path = Path(args.cache)
        with np.load(cache_path, allow_pickle=False) as z:
            tr = {k[3:]: z[k] for k in z.files if k.startswith("tr_")}
            va = {k[3:]: z[k] for k in z.files if k.startswith("va_")}
        print(f"[Cache Loaded] {cache_path} (train={len(tr['y'])}, val={len(va['y'])})", flush=True)
    else:
        ckpt_path = Path(args.checkpoint) if args.checkpoint else discover_b2_checkpoint()
        if ckpt_path is None or not ckpt_path.exists():
            raise FileNotFoundError("Could not find Step B2 checkpoint; pass --checkpoint explicitly")
        print(f"[Loading Model] {ckpt_path} on {dev}", flush=True)
        model, ckpt = load_model(ckpt_path, dev)
        model.eval()
        tr = extract_split(model, ckpt, args.data_root, "train", dev, args.batch_size, args.num_workers)
        va = extract_split(model, ckpt, args.data_root, "val", dev, args.batch_size, args.num_workers)

        cache_path = out_dir / "task_space.npz"
        payload = {f"tr_{k}": v for k, v in tr.items()}
        payload.update({f"va_{k}": v for k, v in va.items()})
        np.savez_compressed(cache_path, **payload)
        print(f"[Extracted & Cached] -> {cache_path} (train={len(tr['y'])}, val={len(va['y'])})", flush=True)

    lupi_path = args.lupi_bank
    if lupi_path is None and Path("runs/lupi_teacher_s42/teacher_train.npz").exists():
        lupi_path = "runs/lupi_teacher_s42/teacher_train.npz"

    report = run_probe(tr, va, args.data_root, device=str(dev), lupi_bank_path=lupi_path, top_m=args.top_m)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Report saved -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
