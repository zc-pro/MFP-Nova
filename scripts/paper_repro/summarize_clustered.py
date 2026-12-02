"""Export complete Val/Test metrics and a small result archive from one batch."""
import argparse
import csv
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from mfp_nova.metrics import evaluate_metrics, fit_global_threshold
from mfp_nova.multimodal import function_projection
from mfp_nova.paper_benchmark import read_data

FIELDS = ("sample_jaccard", "sample_precision", "sample_recall", "exact_match", "hamming_loss",
          "macro_ap", "micro_ap", "macro_f1", "micro_f1", "tail_macro_ap", "mfp_detection_f1")


def prediction_arrays(path):
    with np.load(path) as source:
        arrays = {key: source[key] for key in source.files}
    # Original paper exports use row_ids; the common decoder interface uses row_id.
    if "row_id" in arrays and "row_ids" in arrays and not np.array_equal(arrays["row_id"], arrays["row_ids"]):
        raise ValueError(f"Conflicting row_id and row_ids: {path}")
    if "row_id" not in arrays:
        arrays["row_id"] = arrays["row_ids"]
    arrays.setdefault("row_ids", arrays["row_id"])
    return arrays


def summarize(output, data_root, package=True):
    records, tables, data_cache = [], [], {}
    completed = 0
    prediction_paths = set()
    comparisons = [path for task in ("major15", "fine39", "mtp15")
                   for path in sorted(output.glob(f"*/{task}/training/**/comparison.json"))]
    for path in comparisons:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("smoke_test"):
            continue
        task = report["task"]
        if task not in data_cache:
            data_cache[task] = read_data(data_root, task)
        data = data_cache[task]
        support = data["y"][data["splits"] == "train"].sum(0)
        arrays = {}
        for split in ("val", "test"):
            predictions = path.parent / f"{split}_predictions.npz"
            arrays[split] = prediction_arrays(predictions)
            values = arrays[split]
            scores = values["probabilities"]
            if (scores.shape != values["targets"].shape or not np.isfinite(scores).all()
                    or not ((scores >= 0) & (scores <= 1)).all()):
                raise ValueError(f"Invalid probability array: {predictions}")
            selected = np.flatnonzero(data["splits"] == split)
            if (not np.array_equal(values["row_id"], data["rows"][selected])
                    or not np.array_equal(values["label_names"], data["labels"])
                    or not np.array_equal(values["targets"], data["y"][selected])):
                raise ValueError(f"Prediction rows or labels differ from {data_root}: {predictions}")
            prediction_paths.add(predictions)
        protocol = report["metric_protocol"]
        if protocol["metric_suite"] == "traditional5" and protocol["threshold_strategy"] == "global":
            global_threshold = float(report["threshold"])
            global_source = "saved_Validation_threshold"
        elif protocol["metric_suite"] in ("jaccard", "micro_f1"):
            # For a fixed-threshold selected checkpoint, fit only on its saved Val scores.
            global_threshold = fit_global_threshold(arrays["val"]["targets"], arrays["val"]["probabilities"])
            global_source = "fitted_on_saved_Validation_predictions"
        else:
            raise ValueError(f"Unsupported checkpoint selection protocol: {path}: {protocol}")
        for split, values in arrays.items():
            y, p = values["targets"], values["probabilities"]
            for decision, threshold, origin in (("val_global", global_threshold, global_source),
                                                ("fixed_0.50", 0.5, "constant_0.50")):
                metrics = evaluate_metrics(y, p, threshold, support, function_projection(data["labels"], task))
                record = {"model": report["model"], "task": task, "split": split,
                          "rows": len(y), "seed": report["seed"], "best_epoch": report["best_epoch"],
                          "selection_suite": protocol["metric_suite"],
                          "decision_rule": decision, "threshold": threshold, "threshold_source": origin,
                          "metric_protocol": protocol,
                          "source": str(path.relative_to(output)), "metrics": metrics}
                records.append(record)
                row = {key: record[key] for key in ("model", "task", "split", "rows", "seed", "best_epoch",
                                                   "selection_suite", "decision_rule", "threshold", "source")}
                scores = {**metrics, "mfp_detection_f1": metrics.get("mfp_detection", {}).get("f1")}
                row.update({f"{key}_pct": None if scores.get(key) is None else 100 * scores[key] for key in FIELDS})
                tables.append(row)
        completed += 1
    result = {"data_root": str(data_root), "completed_trainings": completed,
              "units": "JSON metrics are fractions; CSV columns ending in _pct are percentages",
              "comparison": "Two decision rules on the SAME selected checkpoint; fixed_0.50 is not a new checkpoint selection",
              "metric_definitions": {"accuracy": "sample Jaccard", "ap": "average precision",
                                     "mfp_detection_f1": ">=2 independent functional axes when a projection is defined; otherwise unrecorded, not label-count F1"},
              "prediction_format": {"row_id": "original dataset row ID; row_ids is a compatibility alias",
                                    "probabilities": "unchanged model probabilities; not calibration or EJ-decoded decisions",
                                    "predicted": "if present, the original model decision; new decoders must read probabilities"},
              "records": records}
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    columns = ["model", "task", "split", "rows", "seed", "best_epoch", "selection_suite", "decision_rule", "threshold", "source"]
    columns += [f"{key}_pct" for key in FIELDS]
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(tables)
    print(f"Completed trainings: {completed}; metric rows: {len(records)}; CSV: {output / 'metrics.csv'}")
    for row in tables:
        if row["split"] == "test":
            mfp = row["mfp_detection_f1_pct"]
            mfp_text = "unrecorded" if mfp is None else f"{mfp:.2f}%"
            print(f"{row['task']:7} {row['model']:14} {row['decision_rule']:10} "
                  f"threshold={row['threshold']:.2f} Acc={row['sample_jaccard_pct']:.2f}% "
                  f"MacroAP={row['macro_ap_pct']:.2f}% MicroF1={row['micro_f1_pct']:.2f}% "
                  f"MFP-F1={mfp_text}")
    if package:
        archive = output / "results.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
            for path in sorted(output.rglob("*")):
                # Retain task settings and predictions; omit model weights and PLM caches.
                if path in prediction_paths:
                    buffer = BytesIO()
                    np.savez_compressed(buffer, **prediction_arrays(path))
                    zipped.writestr(path.relative_to(output).as_posix(), buffer.getvalue())
                elif path.is_file() and (path.suffix in (".json", ".jsonl", ".log", ".yaml", ".tsv")
                                         or path == output / "metrics.csv"):
                    zipped.write(path, path.relative_to(output))
        print(f"Archive: {archive}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data/therapeutic_2025_v2")
    parser.add_argument("--no-archive", action="store_true", help="Use while training is still running")
    args = parser.parse_args()
    summarize(args.output.resolve(), args.data_root.resolve(), not args.no_archive)


if __name__ == "__main__":
    main()
