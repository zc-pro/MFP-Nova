"""Collect the completed v2 global/fixed-0.5 and full MTP15 runs; never train models."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_STORED

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_clustered import summarize

MODELS = ("METFAN", "iMFP-LG", "AMCL", "SA-MTP-single", "TheraPep-AI")
CHECKPOINTS = {"METFAN": "best_model.pth", "iMFP-LG": "model.bin", "AMCL": "model.pth",
               "SA-MTP-single": "best_model.pth", "TheraPep-AI": "best.pt"}
PROJECT = Path(__file__).resolve().parents[2]


def latest(projects, pattern):
    matches = sorted(projects.glob(pattern), key=lambda p: p.name)
    if not matches:
        raise FileNotFoundError(f"No run matching {projects / pattern}")
    return matches[-1]


def check_completed(run, expected, suite):
    actual = []
    for path in sorted(run.glob("*/*/training/**/comparison.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("smoke_test"):
            continue
        key = (report["model"], report["task"])
        if report["metric_protocol"]["metric_suite"] != suite:
            raise ValueError(f"Wrong selection protocol: {path}")
        checkpoint = path.parent / CHECKPOINTS[report["model"]]
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
        actual.append(key)
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Incomplete/duplicate tasks in {run}: expected={sorted(expected)}, found={actual}")


def collect(projects, output):
    jac = projects / "MFP-Nova-paper-jaccard-20261201_113253/runs"
    mtp = latest(projects, "MFP-Nova-mtp15-full-*/runs/mtp15_five_jaccard_s42_*")
    mtp_data = Path(json.loads((mtp / "METFAN/mtp15/task.json").read_text(encoding="utf-8"))["data_root"])
    v2_data = projects / "MFP-Nova/data/therapeutic_2025_v2"
    both = ("major15", "fine39")
    expected = lambda models, tasks: {(m, t) for m in models for t in tasks}
    batches = [
        ("v2_global", projects / "MFP-Nova-paper-v2-20261201_011547/runs/paper_v2_traditional5_s42_20261201_014259",
         v2_data, expected(MODELS, both), "traditional5"),
        ("v2_jaccard_four", jac / "paper_v2_jaccard_s42_20261201_113701",
         v2_data, expected([m for m in MODELS if m != "iMFP-LG"], both), "jaccard"),
        ("v2_jaccard_imfp", latest(projects, str((jac / "imfp_v2_jaccard_s42_*").relative_to(projects))),
         v2_data, expected(["iMFP-LG"], both), "jaccard"),
        ("mtp15_jaccard", mtp, mtp_data, expected(MODELS, ["mtp15"]), "jaccard"),
    ]
    output.mkdir(parents=True, exist_ok=False)
    all_rows, reports, archives = [], [], []
    for name, run, data, tasks, suite in batches:
        print(f"\nChecking {name}: {run}", flush=True)
        check_completed(run, tasks, suite)
        result = summarize(run, data, package=True)
        with (run / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            all_rows.extend({"batch": name, "run": str(run), **row} for row in csv.DictReader(stream))
        reports.append({"batch": name, "run": str(run), "data_root": str(data),
                        "completed_trainings": result["completed_trainings"], "records": len(result["records"])})
        archives.append((run / "results.zip", f"{name}/results.zip"))
    fields = list(all_rows[0])
    for name, rows in (("metrics_all.csv", all_rows),
                       ("test_metrics.csv", [r for r in all_rows if r["split"] == "test"])):
        with (output / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps({"batches": reports,
        "completed_trainings": sum(r["completed_trainings"] for r in reports),
        "metric_rows": len(all_rows), "test_metric_rows": sum(r["split"] == "test" for r in all_rows),
        "scope": "v2 two selection protocols plus full MTP15; not the four external benchmarks",
        "checks": "task completion, selection suite, checkpoint presence, prediction identity/label alignment and valid probabilities; no checkpoint re-inference",
        "units": "CSV _pct columns are percentages; missing MFP-F1 is unrecorded, not zero"}, indent=2), encoding="utf-8")
    with ZipFile(output / "paper_results.zip", "w", ZIP_STORED) as z:
        for path, name in archives:
            z.write(path, name)
        for name in ("metrics_all.csv", "test_metrics.csv", "summary.json"):
            z.write(output / name, name)
    print(f"\nCompleted: 25/25 trainings; {len(all_rows)} metric rows; output: {output}", flush=True)
    print(f"Download: {output / 'paper_results.zip'}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projects", type=Path, default=Path.home() / "wuzhencheng/projects")
    p.add_argument("--output", type=Path, default=PROJECT / "runs" / f"paper_results_{datetime.now():%Y%m%d_%H%M%S}")
    a = p.parse_args()
    collect(a.projects.resolve(), a.output.resolve())
