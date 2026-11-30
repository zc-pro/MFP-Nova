"""Fit Val-calibrated Structured-EJ decision.json for a trained DualPathMFP checkpoint and optionally evaluate Test."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mfp_nova.bio_taxonomy import granularity_mutex_matrix, partial_label_bio_eval
from mfp_nova.data import PeptideData
from mfp_nova.decisions import apply_decision, compute_train_pair_coupling
from mfp_nova.metrics import evaluate_metrics
from mfp_nova.multimodal import function_projection, label_statistics
from probe_stage2b_offline import fit_prior_aware_bce, logit, sample_jaccard
from probe_stage5_b0 import eval_5fold_b0


def fit_decision_from_val(checkpoint_path, predictions_path=None, data_root=None, task=None,
                          top_m=8, output_path=None):
    ckpt_path = Path(checkpoint_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]

    pred_path = Path(predictions_path) if predictions_path else ckpt_path.parent / f"{ckpt_path.stem}_validation.npz"
    if not pred_path.exists():
        raise FileNotFoundError(f"Validation predictions not found: {pred_path}")

    with np.load(pred_path, allow_pickle=False) as z:
        split = str(z["split"].item()) if "split" in z else "val"
        if split != "val":
            raise ValueError(f"Decision fitting requires split='val', got '{split}'")
        pred_task = str(z["task"].item()) if "task" in z else ckpt.get("track", cfg["data"]["track"])
        task = task or pred_task
        if task not in ("fine39", "major15"):
            raise ValueError(f"Unsupported task '{task}'; expected fine39|major15")
        data_root = str(data_root or cfg["data"]["root"])

        data = PeptideData(data_root, task)
        tr_idx = data.indices("train")
        va_idx = data.indices("val")
        labels = list(data.labels)
        if z["label_names"].tolist() != labels:
            raise ValueError("Validation predictions label order differs from dataset")
        if not np.array_equal(z["row_id"], data.rows[va_idx]):
            raise ValueError("Validation predictions row_id differs from dataset Validation cohort")

        probs = np.asarray(z["probabilities"], dtype=np.float64)
        y_val = np.asarray(z["targets"], dtype=bool)
        if not np.array_equal(y_val, data.y[va_idx].astype(bool)):
            raise ValueError("Validation targets differ from dataset annotations")

    clusters_val = np.asarray(data.clusters[va_idx])
    stats = label_statistics(data.y[tr_idx], data.clusters[tr_idx], labels)
    log_pos_w = np.log(np.maximum(np.asarray(stats["positive_weights"], dtype=np.float64), 1e-6))

    is_fine = task == "fine39"
    mutex = granularity_mutex_matrix(labels) if is_fine else None
    pair_mat = compute_train_pair_coupling(data.y[tr_idx], mutex_matrix=mutex, smoothing=25.0, clip=4.0)

    oof_summary = eval_5fold_b0(
        [probs], y_val, clusters_val, log_pos_w, labels, mutex, pair_mat, top_m=top_m,
    )

    fold_pairs = oof_summary["fold_pair_card"]
    pair_weight = float(np.median([pw for pw, _ in fold_pairs]))
    card_bias = float(np.median([cb for _, cb in fold_pairs]))
    alpha, beta0, beta1 = fit_prior_aware_bce(logit(probs), y_val.astype(np.float32), log_pos_w)

    decision = {
        "rule": "structured_expected_jaccard",
        "task": task,
        "labels": labels,
        "fit_split": "val",
        "checkpoint": str(ckpt_path),
        "predictions": str(pred_path),
        "alpha": float(alpha),
        "beta0": float(beta0),
        "beta1": float(beta1),
        "log_positive_weights": [float(x) for x in log_pos_w],
        "top_m": int(top_m),
        "granularity_mutex": bool(is_fine),
        "pair_matrix": pair_mat.tolist(),
        "pair_weight": pair_weight,
        "card_bias": card_bias,
        "oof_validation_summary": oof_summary,
    }

    val_pred = apply_decision(probs, labels, task, decision)
    full_val_metrics = evaluate_metrics(
        y_val.astype(np.float32), probs, float(ckpt.get("threshold", 0.5)),
        data.y[tr_idx].sum(0), function_projection(labels, task), predicted=val_pred,
    )
    decision["full_val_decoded_jaccard_pct"] = round(float(sample_jaccard(y_val, val_pred)), 4)
    decision["full_val_mfp_f1_pct"] = round(float(full_val_metrics["mfp_detection"]["f1"]) * 100.0, 4)
    if is_fine:
        decision["full_val_bio_eval"] = partial_label_bio_eval(y_val, val_pred, labels)

    out_path = Path(output_path) if output_path else ckpt_path.parent / f"{ckpt_path.stem}_structured_ej_decision.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path, decision, ckpt, data_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Trained checkpoint .pt (e.g. runs/.../best.pt)")
    parser.add_argument("--predictions", default=None, help="Aligned Val .npz (default: <ckpt_stem>_validation.npz)")
    parser.add_argument("--data-root", default=None, help="Dataset root (default: checkpoint config data.root)")
    parser.add_argument("--task", default=None, choices=("fine39", "major15"))
    parser.add_argument("--top-m", type=int, default=8)
    parser.add_argument("--output", default=None, help="Output decision.json path")
    parser.add_argument("--eval-test", action="store_true",
                        help="Explicitly run mfp_nova.research.evaluate on split='test' with this decision.json")
    parser.add_argument("--test-output", default=None, help="Test JSON path when --eval-test is set (default: <ckpt_dir>/test.json)")
    parser.add_argument("--device", default="cpu", help="Device for --eval-test (default: cpu)")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    out_path, decision, ckpt, data_root = fit_decision_from_val(
        args.checkpoint, args.predictions, args.data_root, args.task, args.top_m, args.output,
    )
    oof = decision["oof_validation_summary"]
    print(f"[Saved Decision] -> {out_path}")
    print(f"  5-Fold OOF Val | Raw@0.50={oof['raw050_pct']:.4f}% | EJ={oof['ej_pct']:.4f}% "
          f"| FixMutex={oof['fixed_mutex_ej_pct']:.4f}% | StructEJ={oof['structured_ej_pct']:.4f}%")
    print(f"  Params: alpha={decision['alpha']:.4f}, beta0={decision['beta0']:.4f}, beta1={decision['beta1']:.4f}, "
          f"pair_w={decision['pair_weight']:.3f}, card_bias={decision['card_bias']:.3f}")

    if args.eval_test:
        from mfp_nova.research import evaluate

        ckpt_path = Path(args.checkpoint)
        cfg = ckpt["config"]
        test_out = Path(args.test_output) if args.test_output else ckpt_path.parent / "test.json"
        test_pred = test_out.with_name(f"{test_out.stem}_predictions.npz")
        result = evaluate(
            str(ckpt_path), data_root, cfg["data"]["features"], "test", args.device,
            str(test_out), predictions=str(test_pred), batch_size=args.batch_size,
            decision_path=str(out_path),
            peptide_feature_root=cfg["data"].get("peptide_features"),
            orth_feature_root=cfg["data"].get("orth_features"),
        )
        m = result["metrics"]
        print(f"[Evaluated Test] -> {test_out}")
        print(f"  Test SampleJaccard={m['sample_jaccard']*100:.4f}% | MacroAP={m['macro_ap']*100:.4f}% "
              f"| MicroF1={m['micro_f1']*100:.4f}% | MFP-F1={m['mfp_detection']['f1']*100:.4f}%")


if __name__ == "__main__":
    main()
