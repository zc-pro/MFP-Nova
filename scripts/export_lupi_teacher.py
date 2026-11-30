"""Stage 5 Step B2: Export Train-only LUPI privileged teacher targets (3Di/ProtT5 latents + calibrated soft probs)."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from mfp_nova.data import PeptideData
from mfp_nova.multimodal import MultimodalData, MultimodalPeptides, collate_multimodal, label_statistics
from mfp_nova.research import load_model, to_device, validate_cache
from probe_stage2b_offline import fit_prior_aware_bce, sigmoid


def latest_ckpt(pat, ckpt_name="best_macro_ap.pt"):
    hits = sorted(Path("runs").glob(pat))
    if not hits:
        return None
    p = hits[-1] / "model" / ckpt_name
    return p if p.exists() else None


def parse_teacher_spec(spec):
    """Parse 'role=path[:weight]'."""
    role, rest = spec.split("=", 1)
    if ":" in rest and not rest.endswith(".pt"):
        path_str, w_str = rest.rsplit(":", 1)
        weight = float(w_str)
    else:
        path_str, weight = rest, 1.0
    if role not in ("prost", "prot", "aux"):
        raise ValueError(f"Unsupported teacher role '{role}'; expected prost|prot|aux")
    return role, Path(path_str), weight


@torch.inference_mode()
def run_teacher_split(model, checkpoint, data_root, split, device, batch_size=64, collect_latent=False):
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
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_multimodal)

    logits_list, y_list, row_list, latent_list = [], [], [], []
    for batch in loader:
        row_list.append(batch["row_id"].numpy().astype(np.int64))
        y_list.append(batch["y"].numpy().astype(np.float32))
        out = model(to_device(batch, device))
        logits_list.append(out["logits"].detach().float().cpu().numpy())
        if collect_latent and "path_b_latent_vec" in out:
            vec = out["path_b_latent_vec"].detach().float()
            vec = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            latent_list.append(vec.cpu().numpy())

    latents = np.concatenate(latent_list, axis=0) if latent_list else None
    return (
        np.concatenate(row_list, axis=0),
        np.concatenate(logits_list, axis=0),
        np.concatenate(y_list, axis=0),
        latents,
    )


def export_lupi_pack(teacher_specs, data_root, output_path, task="fine39", device="cuda:0",
                     temperature=1.5, batch_size=64, calibration_split="train"):
    data = PeptideData(data_root, task)
    tr_idx = data.indices("train")
    train_rows = data.rows[tr_idx].astype(np.int64)
    stats = label_statistics(data.y[tr_idx], data.clusters[tr_idx], data.labels)
    log_pos_w = np.log(np.maximum(np.asarray(stats["positive_weights"], dtype=np.float64), 1e-6))

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    weighted_probs = None
    total_weight = 0.0
    latent_prost, latent_prot = None, None
    meta_teachers = []

    for role, ckpt_path, weight in teacher_specs:
        print(f"[Teacher:{role}] Loading {ckpt_path} (weight={weight})", flush=True)
        model, ckpt = load_model(ckpt_path, dev)
        if ckpt.get("track") != task:
            raise ValueError(f"Teacher {ckpt_path} track={ckpt.get('track')} != requested task={task}")
        model.eval()

        collect_lat = role in ("prost", "prot")
        tr_rows, z_tr, y_tr, lat_tr = run_teacher_split(
            model, ckpt, data_root, "train", dev, batch_size=batch_size, collect_latent=collect_lat,
        )
        if not np.array_equal(tr_rows, train_rows):
            # Re-align cleanly by row_id if split order differs
            lookup = {int(r): k for k, r in enumerate(tr_rows)}
            order = np.array([lookup[int(r)] for r in train_rows], dtype=np.int64)
            z_tr = z_tr[order]
            y_tr = y_tr[order]
            if lat_tr is not None:
                lat_tr = lat_tr[order]

        if calibration_split == "train":
            a, b0, b1 = fit_prior_aware_bce(z_tr, y_tr, log_pos_w)
        elif calibration_split == "val":
            _, z_val, y_val, _ = run_teacher_split(
                model, ckpt, data_root, "val", dev, batch_size=batch_size, collect_latent=False,
            )
            a, b0, b1 = fit_prior_aware_bce(z_val, y_val, log_pos_w)
        elif calibration_split == "none":
            a, b0, b1 = 1.0, 0.0, 0.0
        else:
            raise ValueError(f"Unsupported calibration_split '{calibration_split}'; expected train|val|none")

        z_cal_tr = a * z_tr + b0 - b1 * log_pos_w[None, :]
        p_soft = sigmoid(z_cal_tr / float(temperature))

        weighted_probs = (p_soft * weight) if weighted_probs is None else (weighted_probs + p_soft * weight)
        total_weight += weight
        if role == "prost" and lat_tr is not None and latent_prost is None:
            latent_prost = lat_tr.astype(np.float16)
        elif role == "prot" and lat_tr is not None and latent_prot is None:
            latent_prot = lat_tr.astype(np.float16)

        meta_teachers.append({
            "role": role, "checkpoint": str(ckpt_path), "weight": weight,
            "best_epoch": ckpt.get("best_epoch"), "cal_split": calibration_split,
            "cal_alpha": a, "cal_beta0": b0, "cal_beta1": b1,
        })
        print(f"  cal({calibration_split})=(a={a:.3f}, b0={b0:.3f}, b1={b1:.3f}) | "
              f"mean_soft={p_soft.mean():.4f} | latent={'yes' if lat_tr is not None else 'no'}", flush=True)

    teacher_probs = (weighted_probs / max(total_weight, 1e-8)).astype(np.float16)
    payload = {
        "row_id": train_rows,
        "teacher_probs": teacher_probs,
        "latent_prost": latent_prost if latent_prost is not None else np.zeros((0, 0), dtype=np.float16),
        "latent_prot": latent_prot if latent_prot is not None else np.zeros((0, 0), dtype=np.float16),
        "metadata_json": np.array(json.dumps({
            "task": task,
            "calibration_split": calibration_split,
            "temperature": float(temperature),
            "teachers": meta_teachers,
            "train_rows": int(len(train_rows)),
        }, ensure_ascii=False)),
    }
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    print(f"[DONE] Saved LUPI teacher pack -> {out} (task={task}, probs={teacher_probs.shape}, "
          f"prost={payload['latent_prost'].shape}, prot={payload['latent_prot'].shape})", flush=True)
    return out


def discover_default_teachers(task="fine39"):
    if task != "fine39":
        return []
    specs = []
    for role, pat in [
        ("prost", "stage35_clean_s42_*/dp35_prost_pure_b0"),
        ("prot", "stage35_prot_s42_*/dp35_prot_b0"),
        ("aux", "stage35_clean_s42_*/dp35_esm_b0"),
        ("aux", "stage4_bio_s42_*/dp35_esm_bio"),
        ("aux", "stage4_phys_s42_*/dp4_esm_bio_phys_cb"),
        ("aux", "stage4_phys_s42_*/dp4_prost_bio"),
    ]:
        p = latest_ckpt(pat, "best_macro_ap.pt")
        if p is not None:
            specs.append((role, p, 1.0))
    return specs


def main():
    parser = argparse.ArgumentParser(description="Export Train-only LUPI teacher targets from Stage 3.5/4 checkpoints")
    parser.add_argument("--data-root", default="data/therapeutic_2025")
    parser.add_argument("--task", default="fine39", choices=("fine39", "major15"))
    parser.add_argument("--teacher", action="append", default=[],
                        help="Repeatable 'role=path[:weight]' (role in prost|prot|aux); omit to auto-discover fine39 Stage 3.5/4 best_macro_ap.pt")
    parser.add_argument("--calibration-split", default="train", choices=("train", "val", "none"),
                        help="Where to fit teacher scale calibration; default 'train' avoids touching Validation")
    parser.add_argument("--temperature", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, help="Output .npz path (e.g. runs/lupi_teacher_s42/teacher_train.npz)")
    args = parser.parse_args()

    specs = [parse_teacher_spec(s) for s in args.teacher] if args.teacher else discover_default_teachers(args.task)
    if not specs:
        raise FileNotFoundError(f"No teacher checkpoints found for task={args.task}; pass --teacher role=path explicitly")
    export_lupi_pack(
        specs, args.data_root, args.output, task=args.task, device=args.device,
        temperature=args.temperature, batch_size=args.batch_size, calibration_split=args.calibration_split,
    )


if __name__ == "__main__":
    main()
