"""Stage 5 Step B0 CPU Probe: Fixed Mutex-EJ renormalization + Train-fixed pairwise Structured-EJ."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from mfp_nova.bio_taxonomy import granularity_mutex_matrix, partial_label_bio_eval
from mfp_nova.data import PeptideData
from mfp_nova.decisions import compute_train_pair_coupling, expected_jaccard_decode
from mfp_nova.multimodal import label_statistics
from probe_stage2b_offline import cluster_folds, fit_prior_aware_bce, logit, sample_jaccard, sigmoid


def latest_run(pat):
    hits = sorted(Path("runs").glob(pat))
    return hits[-1] if hits else None


def fit_pair_and_card_grid(p_bce_tr, y_tr, mutex, pair_mat, top_m=8):
    """Select global (pair_weight, card_bias) on CV-train fold only (zero Val-fold leakage)."""
    best = (0.0, 0.0)
    best_j = -1.0
    for pw in (0.0, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
        for cb in (-0.20, -0.10, 0.0, 0.10, 0.20):
            pred = expected_jaccard_decode(
                p_bce_tr, top_m=top_m, mutex_matrix=mutex,
                pair_matrix=pair_mat, pair_weight=pw, card_bias=cb,
            )
            j = sample_jaccard(y_tr, pred)
            if j > best_j + 1e-9:
                best_j = j
                best = (pw, cb)
    return best


def eval_5fold_b0(probs_list, y_val, clusters_val, log_pos_w, labels, mutex, pair_mat,
                  weights=None, top_m=8):
    if weights is None:
        weights = [1.0 / len(probs_list)] * len(probs_list)
    folds = cluster_folds(clusters_val, k=5, seed=42)
    logits_list = [logit(p) for p in probs_list]

    oof_raw_blend = sum(w * p for w, p in zip(weights, probs_list))
    oof_cal_logits = np.zeros_like(oof_raw_blend, dtype=np.float32)
    oof_pred_struct = np.zeros_like(y_val, dtype=bool)
    fold_params = []

    for f in range(5):
        tr, va = folds != f, folds == f
        cal_tr = np.zeros_like(logits_list[0][tr], dtype=np.float32)
        cal_va = np.zeros_like(logits_list[0][va], dtype=np.float32)
        for w, lg in zip(weights, logits_list):
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y_val[tr].astype(np.float32), log_pos_w)
            cal_tr += w * (a * lg[tr] + b0 - b1 * log_pos_w[None, :])
            cal_va += w * (a * lg[va] + b0 - b1 * log_pos_w[None, :])
        oof_cal_logits[va] = cal_va

        p_tr = sigmoid(cal_tr)
        p_va = sigmoid(cal_va)
        pw, cb = fit_pair_and_card_grid(p_tr, y_val[tr], mutex, pair_mat, top_m=top_m)
        fold_params.append((pw, cb))
        oof_pred_struct[va] = expected_jaccard_decode(
            p_va, top_m=top_m, mutex_matrix=mutex,
            pair_matrix=pair_mat, pair_weight=pw, card_bias=cb,
        )

    oof_p = sigmoid(oof_cal_logits)
    pred_ej = expected_jaccard_decode(oof_p, top_m=top_m, mutex_matrix=None)
    pred_mej = expected_jaccard_decode(oof_p, top_m=top_m, mutex_matrix=mutex) if mutex is not None else pred_ej

    j_raw = sample_jaccard(y_val, oof_raw_blend >= 0.50)
    j_ej = sample_jaccard(y_val, pred_ej)
    j_mej = sample_jaccard(y_val, pred_mej)
    j_st = sample_jaccard(y_val, oof_pred_struct)
    bio = partial_label_bio_eval(y_val, oof_pred_struct, labels) if mutex is not None else {}

    return {
        "raw050_pct": round(float(j_raw), 4),
        "ej_pct": round(float(j_ej), 4),
        "fixed_mutex_ej_pct": round(float(j_mej), 4),
        "structured_ej_pct": round(float(j_st), 4),
        "delta_vs_ej_pp": round(float(j_st - j_ej), 4),
        "bio_axis_pct": round(float(bio.get("bio_axis_jaccard_pct", 0.0)), 4),
        "partial_label_pct": round(float(bio.get("partial_label_jaccard_pct", 0.0)), 4),
        "gran_zero": int(bio.get("granularity_only_zero_rows", 0)),
        "cross_zero": int(bio.get("cross_axis_zero_rows", 0)),
        "illegal_mutex": int(bio.get("illegal_mutex_rows", 0)),
        "fold_pair_card": fold_params,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 5 Step B0 CPU Probe")
    parser.add_argument("--data-root", default="data/therapeutic_2025")
    parser.add_argument("--top-m", type=int, default=8)
    args = parser.parse_args()

    data = PeptideData(args.data_root, "fine39")
    labels = list(data.labels)
    tr_idx, va_idx = data.indices("train"), data.indices("val")
    y_val = np.asarray(data.y[va_idx], dtype=bool)
    clusters_val = np.asarray(data.clusters[va_idx])

    stats = label_statistics(data.y[tr_idx], data.clusters[tr_idx], labels)
    log_pos_w = np.log(np.maximum(np.asarray(stats["positive_weights"], dtype=np.float64), 1e-6))
    mutex = granularity_mutex_matrix(labels)
    pair_mat = compute_train_pair_coupling(data.y[tr_idx], mutex_matrix=mutex, smoothing=25.0, clip=4.0)

    run_s2b = latest_run("stage2b_cal_s42_20261126_223217")
    run_s35 = latest_run("stage35_clean_s42_*")
    run_s35p = latest_run("stage35_prot_s42_*")
    run_s4b = latest_run("stage4_bio_s42_*")
    run_s4p = latest_run("stage4_phys_s42_*")
    run_b1 = latest_run("stage5_b1_s42_*")
    run_b2 = latest_run("stage5_b2_s42_*")
    run_b3 = latest_run("stage5_b3_s42_*")

    candidates = {
        "dp2_2path_sym04@best": run_s2b / "dp2_2path_sym04/model/best_validation.npz" if run_s2b else None,
        "dp35_esm_b0@best": run_s35 / "dp35_esm_b0/model/best_validation.npz" if run_s35 else None,
        "dp35_esm_b0@best_ap": run_s35 / "dp35_esm_b0/model/best_macro_ap_validation.npz" if run_s35 else None,
        "dp35_prost_pure_b0@best": run_s35 / "dp35_prost_pure_b0/model/best_validation.npz" if run_s35 else None,
        "dp35_prost_pure_b0@best_ap": run_s35 / "dp35_prost_pure_b0/model/best_macro_ap_validation.npz" if run_s35 else None,
        "dp35_prot_b0@best_ap": run_s35p / "dp35_prot_b0/model/best_macro_ap_validation.npz" if run_s35p else None,
        "dp35_esm_bio@best_ap": run_s4b / "dp35_esm_bio/model/best_macro_ap_validation.npz" if run_s4b else None,
        "dp4_esm_bio_phys_cb@best_ap": run_s4p / "dp4_esm_bio_phys_cb/model/best_macro_ap_validation.npz" if run_s4p else None,
        "dp4_prost_bio@best_ap": run_s4p / "dp4_prost_bio/model/best_macro_ap_validation.npz" if run_s4p else None,
        "dp5_b1_esm_stereo@best": run_b1 / "dp5_b1_esm_stereo_aa34/model/best_validation.npz" if run_b1 else None,
        "dp5_b2_esm_lupi@best": run_b2 / "dp5_b2_esm_lupi/model/best_validation.npz" if run_b2 else None,
        "dp5_b2_esm_lupi@best_ap": run_b2 / "dp5_b2_esm_lupi/model/best_macro_ap_validation.npz" if run_b2 else None,
        "dp5_b3_esm_l29_lora@best": run_b3 / "dp5_b3_esm_l29_lora_lupi/model/best_validation.npz" if run_b3 else None,
        "dp5_b3_esm_l29_lora@best_ap": run_b3 / "dp5_b3_esm_l29_lora_lupi/model/best_macro_ap_validation.npz" if run_b3 else None,
    }

    loaded = {}
    for name, path in candidates.items():
        if path is not None and path.exists():
            loaded[name] = dict(np.load(path, allow_pickle=False))

    results = {"single_models": {}, "ensembles": {}}
    print(f"=== Stage 5 Step B0 Probe (top_m={args.top_m}) ===")
    print("--- Single Models ---")
    for name in ("dp2_2path_sym04@best", "dp35_esm_b0@best", "dp35_esm_b0@best_ap",
                 "dp35_prost_pure_b0@best", "dp35_prost_pure_b0@best_ap", "dp35_prot_b0@best_ap",
                 "dp5_b1_esm_stereo@best", "dp5_b2_esm_lupi@best", "dp5_b2_esm_lupi@best_ap",
                 "dp5_b3_esm_l29_lora@best", "dp5_b3_esm_l29_lora@best_ap"):
        if name not in loaded:
            continue
        res = eval_5fold_b0([loaded[name]["probabilities"]], y_val, clusters_val, log_pos_w, labels, mutex, pair_mat, top_m=args.top_m)
        results["single_models"][name] = res
        print(f"  {name:28s} | EJ={res['ej_pct']:.4f}% | FixMutex={res['fixed_mutex_ej_pct']:.4f}% "
              f"| StructEJ={res['structured_ej_pct']:.4f}% ({res['delta_vs_ej_pp']:+.4f}pp) "
              f"| BioAx={res['bio_axis_pct']:.2f}% Partial={res['partial_label_pct']:.2f}% GZ={res['gran_zero']} Ill={res['illegal_mutex']}")

    path_c = None
    if run_s2b and (run_s2b / "dp2_tripath_26m/model/best_validation.npz").exists():
        path_c = np.load(run_s2b / "dp2_tripath_26m/model/best_validation.npz", allow_pickle=False)["path_c_probabilities"]

    print("\n--- Per-Model Calibrated Blends & Branch-Level De-duplicated Blends ---")
    blend_specs = {}
    if all(k in loaded for k in ("dp2_2path_sym04@best", "dp35_esm_bio@best_ap", "dp4_esm_bio_phys_cb@best_ap", "dp4_prost_bio@best_ap", "dp35_prot_b0@best_ap")) and path_c is not None:
        blend_specs["Stage4+prot+sym04+0.10PathC(best_ap,per-model-cal)"] = (
            [loaded["dp2_2path_sym04@best"]["probabilities"], loaded["dp35_esm_bio@best_ap"]["probabilities"],
             loaded["dp4_esm_bio_phys_cb@best_ap"]["probabilities"], loaded["dp4_prost_bio@best_ap"]["probabilities"],
             loaded["dp35_prot_b0@best_ap"]["probabilities"], path_c],
            [0.18, 0.18, 0.18, 0.18, 0.18, 0.10],
        )

    if all(k in loaded for k in ("dp35_esm_b0@best", "dp35_prost_pure_b0@best_ap", "dp35_prot_b0@best_ap",
                                 "dp35_esm_bio@best_ap", "dp4_esm_bio_phys_cb@best_ap", "dp4_prost_bio@best_ap")) and path_c is not None:
        # De-duplicated branch blend: strong Path A + all orthogonal Path Bs + Path C
        blend_specs["BranchDedup(35esm_A + sym04 + 35prost_B + 35prot_B + s4_all + PathC)"] = (
            [loaded["dp35_esm_b0@best"]["path_a_probabilities"],
             loaded["dp2_2path_sym04@best"]["probabilities"],
             loaded["dp35_prost_pure_b0@best_ap"]["path_b_probabilities"],
             loaded["dp35_prot_b0@best_ap"]["path_b_probabilities"],
             loaded["dp35_esm_bio@best_ap"]["probabilities"],
             loaded["dp4_esm_bio_phys_cb@best_ap"]["probabilities"],
             loaded["dp4_prost_bio@best_ap"]["probabilities"],
             path_c],
            [0.14, 0.14, 0.14, 0.14, 0.12, 0.12, 0.12, 0.08],
        )

    if all(k in loaded for k in ("dp5_b2_esm_lupi@best", "dp35_prost_pure_b0@best_ap", "dp35_prot_b0@best_ap",
                                 "dp35_esm_bio@best_ap", "dp4_esm_bio_phys_cb@best_ap", "dp4_prost_bio@best_ap")):
        blend_specs["Stage5B2+Prost+Prot+Stage4(per-model-cal)"] = (
            [loaded["dp5_b2_esm_lupi@best"]["probabilities"],
             loaded["dp35_prost_pure_b0@best_ap"]["path_b_probabilities"],
             loaded["dp35_prot_b0@best_ap"]["path_b_probabilities"],
             loaded["dp35_esm_bio@best_ap"]["probabilities"],
             loaded["dp4_esm_bio_phys_cb@best_ap"]["probabilities"],
             loaded["dp4_prost_bio@best_ap"]["probabilities"]],
            [0.28, 0.15, 0.15, 0.14, 0.14, 0.14],
        )

    for ename, (plist, w) in blend_specs.items():
        res = eval_5fold_b0(plist, y_val, clusters_val, log_pos_w, labels, mutex, pair_mat, weights=w, top_m=args.top_m)
        results["ensembles"][ename] = res
        print(f"  {ename:66s} | EJ={res['ej_pct']:.4f}% | FixMutex={res['fixed_mutex_ej_pct']:.4f}% "
              f"| StructEJ={res['structured_ej_pct']:.4f}% ({res['delta_vs_ej_pp']:+.4f}pp) | GZ={res['gran_zero']} Ill={res['illegal_mutex']}")

    out_dir = Path("runs") / f"probe_stage5_b0_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "summary.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved to {out_path}")


if __name__ == "__main__":
    main()
