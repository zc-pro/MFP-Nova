"""Check a completed MTP15 pipeline run without reporting synthetic-check performance."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from mfp_nova.paper_benchmark import read_data

CHECKPOINTS = {"iMFP-LG": "model.bin", "METFAN": "best_model.pth", "SA-MTP-single": "best_model.pth",
               "AMCL": "model.pth", "TheraPep-AI": "best.pt"}


def check(output, root):
    data = read_data(root, "mtp15")
    if not json.loads((root / "manifest.json").read_text(encoding="utf-8"))["smoke_test"]:
        raise ValueError("This checker expects the explicitly marked smoke cohort")
    completed = 0
    for model, filename in CHECKPOINTS.items():
        paths = list((output / model / "mtp15/training").glob("**/comparison.json"))
        if not paths:
            print(f"PENDING {model}: no completed result")
            continue
        if len(paths) != 1:
            raise ValueError(f"Expected one short training for {model}")
        p = paths[0]
        report = json.loads(p.read_text(encoding="utf-8"))
        if not report.get("smoke_test") or report["metric_protocol"]["metric_suite"] != "jaccard":
            raise ValueError(f"Wrong smoke/selection protocol: {p}")
        if not 1 <= report["best_epoch"] <= 2:
            raise ValueError(f"Wrong selected epoch: {p}")
        if not (p.parent / filename).is_file():
            raise FileNotFoundError(p.parent / filename)
        for split in ("val", "test"):
            keep = data["splits"] == split
            with np.load(p.parent / f"{split}_predictions.npz") as z:
                for key in ("row_id", "targets", "probabilities", "label_names"):
                    if key not in z:
                        raise ValueError(f"Missing {key}: {model}/{split}")
                if not (np.array_equal(z["row_id"], data["rows"][keep])
                        and np.array_equal(z["targets"], data["y"][keep])
                        and np.array_equal(z["label_names"], data["labels"])):
                    raise ValueError(f"Misaligned {model}/{split} predictions")
                scores = z["probabilities"]
                if scores.shape != data["y"][keep].shape or not np.isfinite(scores).all() or not ((scores >= 0) & (scores <= 1)).all():
                    raise ValueError(f"Invalid {model}/{split} probabilities")
                if not np.all(z["thresholds"] == .5):
                    raise ValueError(f"Expected fixed 0.50: {model}/{split}")
        print(f"OK {model}: 15 labels; best_epoch={report['best_epoch']}; checkpoint and aligned Val/Test NPZ present")
        completed += 1
    print(f"Completed checks: {completed}/5; short-run outputs are NOT performance estimates")
    return completed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    a = p.parse_args()
    check(a.output.resolve(), a.data_root.resolve())
