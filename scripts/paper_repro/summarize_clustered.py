"""Export complete Val/Test metrics and a small result archive from one batch."""
import argparse
import csv
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from mfp_nova.metrics import evaluate_metrics
from mfp_nova.multimodal import function_projection
from mfp_nova.paper_benchmark import read_data

FIELDS = ("sample_jaccard", "sample_precision", "sample_recall", "exact_match", "hamming_loss",
          "macro_ap", "micro_ap", "macro_f1", "micro_f1", "tail_macro_ap", "mfp_detection_f1")


def summarize(output, data_root, package=True):
    records, tables, data_cache = [], [], {}
    comparisons = sorted(output.glob("*/major15/training/**/comparison.json"))
    comparisons += sorted(output.glob("*/fine39/training/**/comparison.json"))
    for path in comparisons:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("smoke_test"):
            continue
        task = report["task"]
        if task not in data_cache:
            data_cache[task] = read_data(data_root, task)
        data = data_cache[task]
        support = data["y"][data["splits"] == "train"].sum(0)
        for split in ("val", "test"):
            predictions = path.parent / f"{split}_predictions.npz"
            with np.load(predictions) as values:
                y, p = values["targets"], values["probabilities"]
                selected = np.flatnonzero(data["splits"] == split)
                if (not np.array_equal(values["row_ids"], data["rows"][selected])
                        or not np.array_equal(values["label_names"], data["labels"])
                        or not np.array_equal(y, data["y"][selected])):
                    raise ValueError(f"Prediction rows or labels differ from {data_root}: {predictions}")
                threshold = report["threshold"]
                metrics = evaluate_metrics(y, p, threshold, support, function_projection(data["labels"], task))
            record = {"model": report["model"], "task": task, "split": split,
                      "rows": len(y), "seed": report["seed"], "best_epoch": report["best_epoch"],
                      "threshold": threshold, "metric_protocol": report["metric_protocol"],
                      "source": str(path.relative_to(output)), "metrics": metrics}
            records.append(record)
            row = {key: record[key] for key in ("model", "task", "split", "rows", "seed", "best_epoch", "threshold", "source")}
            values = {**metrics, "mfp_detection_f1": metrics["mfp_detection"]["f1"]}
            row.update({f"{key}_pct": None if values.get(key) is None else 100 * values[key] for key in FIELDS})
            tables.append(row)
    result = {"data_root": str(data_root), "completed_trainings": len(records) // 2,
              "units": "JSON metrics are fractions; CSV columns ending in _pct are percentages",
              "records": records}
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    columns = ["model", "task", "split", "rows", "seed", "best_epoch", "threshold", "source"]
    columns += [f"{key}_pct" for key in FIELDS]
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(tables)
    print(f"Completed trainings: {len(records) // 2}; CSV: {output / 'metrics.csv'}")
    for row in tables:
        if row["split"] == "test":
            print(f"{row['task']:7} {row['model']:14} Acc={row['sample_jaccard_pct']:.2f}% "
                  f"MicroF1={row['micro_f1_pct']:.2f}% MacroAP={row['macro_ap_pct']:.2f}%")
    if package:
        archive = output / "results.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
            for path in sorted(output.rglob("*")):
                # Retain task settings and predictions; omit model weights and PLM caches.
                if path.is_file() and (path.name in ("val_predictions.npz", "test_predictions.npz")
                                       or path.suffix in (".json", ".jsonl", ".log", ".yaml", ".tsv")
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
