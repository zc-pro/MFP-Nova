import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.paper_repro import collect_paper_results as collector
from mfp_nova.metric_protocol import protocol_description


def test_collects_25_distinct_trainings_and_keeps_protocols_separate(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    jac = projects / "MFP-Nova-paper-jaccard-20261201_113253/runs"
    v2 = projects / "MFP-Nova-paper-v2-20261201_011547/runs/paper_v2_traditional5_s42_20261201_014259"
    mtp = projects / "MFP-Nova-mtp15-full-20261201_182935/runs/mtp15_five_jaccard_s42_20261201_183050"
    batches = [(v2, collector.MODELS, ("major15", "fine39"), "traditional5"),
               (jac / "paper_v2_jaccard_s42_20261201_113701", [m for m in collector.MODELS if m != "iMFP-LG"], ("major15", "fine39"), "jaccard"),
               (jac / "imfp_v2_jaccard_s42_20261201_180000", ["iMFP-LG"], ("major15", "fine39"), "jaccard"),
               (mtp, collector.MODELS, ["mtp15"], "jaccard")]
    labels = ["antifungal", "anticancer"]
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 1], [1, 0], [1, 1]])
    data = {"rows": np.arange(6), "labels": labels, "y": y,
            "splits": np.array(["train", "train", "val", "val", "test", "test"])}
    # Use the real exporter, replacing only fixture data access.
    monkeypatch.setitem(collector.summarize.__globals__, "read_data", lambda *_: data)
    for run, models, tasks, suite in batches:
        for model in models:
            for task in tasks:
                leaf = run / model / task / "training/seed42"
                leaf.mkdir(parents=True)
                report = {"model": model, "task": task, "seed": 42, "best_epoch": 1, "threshold": .5,
                          "metric_protocol": protocol_description(suite, "global")}
                (leaf / "comparison.json").write_text(json.dumps(report))
                (leaf / collector.CHECKPOINTS[model]).write_bytes(b"fixture placeholder, not a real model")
                for split, ix in (("val", [2, 3]), ("test", [4, 5])):
                    np.savez_compressed(leaf / f"{split}_predictions.npz", targets=y[ix],
                                        probabilities=np.array([[.7, .2], [.4, .8]]), row_id=np.array(ix), label_names=labels)
    (mtp / "METFAN/mtp15/task.json").write_text(json.dumps({"data_root": str(tmp_path / "mtp_input")}))
    output = tmp_path / "collected"
    collector.collect(projects, output)
    report = json.loads((output / "summary.json").read_text())
    assert report["completed_trainings"] == 25
    assert report["metric_rows"] == 100
    assert report["test_metric_rows"] == 50
    with (output / "test_metrics.csv").open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert {r["selection_suite"] for r in rows} == {"traditional5", "jaccard"}
    assert all(r["mfp_detection_f1_pct"] == "" for r in rows if r["task"] == "mtp15")
    with ZipFile(output / "paper_results.zip") as zipped:
        assert sum(p.endswith("/results.zip") for p in zipped.namelist()) == 4


def test_missing_training_is_not_treated_as_complete(tmp_path):
    with pytest.raises(ValueError, match="Incomplete/duplicate"):
        collector.check_completed(tmp_path, {("iMFP-LG", "fine39")}, "jaccard")
