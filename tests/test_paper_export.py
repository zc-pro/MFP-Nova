"""Prediction-only reporting must preserve identities and never fit on Test."""
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from scripts.paper_repro import summarize_clustered as exporter
from mfp_nova.metric_protocol import protocol_description


@pytest.fixture
def batch(tmp_path, monkeypatch):
    labels = ["antifungal", "drug_delivery__cell_penetrating", "antimicrobial__unknown"]
    targets = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]])
    data = {"rows": np.arange(6), "labels": labels, "y": targets,
            "splits": np.array(["train", "train", "val", "val", "test", "test"])}
    leaf = tmp_path / "fixture/fine39/training/seed42_epochs1"
    leaf.mkdir(parents=True)
    report = {"model": "synthetic_fixture_only", "task": "fine39", "seed": 42,
              "best_epoch": 1, "threshold": 0.3,
              "metric_protocol": protocol_description("traditional5", "global")}
    (leaf / "comparison.json").write_text(json.dumps(report), encoding="utf-8")
    probabilities = {"val": np.array([[.8, .3, .2], [.1, .2, .35]]),
                     "test": np.array([[.45, .35, .4], [.25, .6, .45]])}
    for split, selected in (("val", [2, 3]), ("test", [4, 5])):
        np.savez_compressed(leaf / f"{split}_predictions.npz", targets=targets[selected],
                            probabilities=probabilities[split], row_ids=np.array(selected),
                            label_names=np.array(labels))
    monkeypatch.setattr(exporter, "read_data", lambda *_: data)
    return tmp_path, leaf, data, probabilities, report


def test_paired_decisions_and_portable_probabilities(batch, monkeypatch):
    output, leaf, _, probabilities, _ = batch
    def forbidden_fit(*_):
        raise AssertionError("The saved traditional5 threshold must be reused")
    monkeypatch.setattr(exporter, "fit_global_threshold", forbidden_fit)
    result = exporter.summarize(output, Path("fixture"))
    assert result["completed_trainings"] == 1
    assert len(result["records"]) == 4
    for split in ("val", "test"):
        global_result, fixed_result = [row for row in result["records"] if row["split"] == split]
        assert global_result["threshold"] == .3
        assert fixed_result["threshold"] == .5
        assert global_result["metrics"]["macro_ap"] == fixed_result["metrics"]["macro_ap"]
    with ZipFile(output / "results.zip") as zipped:
        for split in ("val", "test"):
            member = (leaf / f"{split}_predictions.npz").relative_to(output).as_posix()
            with np.load(BytesIO(zipped.read(member))) as arrays:
                assert np.array_equal(arrays["row_id"], arrays["row_ids"])
                assert np.array_equal(arrays["probabilities"], probabilities[split])
    with np.load(leaf / "val_predictions.npz") as original:
        assert "row_id" not in original.files  # Exporting must not rewrite original predictions.


def test_fixed_checkpoint_global_threshold_uses_only_val(batch, monkeypatch):
    output, leaf, data, probabilities, report = batch
    report.update(threshold=.5, metric_protocol=protocol_description("jaccard", "global"))
    (leaf / "comparison.json").write_text(json.dumps(report), encoding="utf-8")
    seen = []
    def fit_val(targets, scores):
        seen.append((targets.copy(), scores.copy()))
        return .3
    monkeypatch.setattr(exporter, "fit_global_threshold", fit_val)
    result = exporter.summarize(output, Path("fixture"), package=False)
    assert len(seen) == 1
    assert np.array_equal(seen[0][0], data["y"][[2, 3]])
    assert np.array_equal(seen[0][1], probabilities["val"])
    assert all(row["selection_suite"] == "jaccard" for row in result["records"])
    assert {row["threshold"] for row in result["records"]} == {.3, .5}


def test_misaligned_predictions_fail_before_reporting(batch):
    output, leaf, data, probabilities, _ = batch
    np.savez_compressed(leaf / "test_predictions.npz", targets=data["y"][[4, 5]],
                        probabilities=probabilities["test"], row_ids=np.array([5, 4]),
                        label_names=np.array(data["labels"]))
    with pytest.raises(ValueError, match="rows or labels differ"):
        exporter.summarize(output, Path("fixture"), package=False)


def test_mtp15_exports_without_fabricating_mfp_f1(batch):
    output, leaf, data, _, report = batch
    mtp = output / "fixture/mtp15"
    leaf.parents[1].rename(mtp)
    leaf = mtp / "training" / leaf.name
    data["labels"] = ["AMP", "ABP", "ACP"]
    report["task"] = "mtp15"
    (leaf / "comparison.json").write_text(json.dumps(report), encoding="utf-8")
    for split in ("val", "test"):
        path = leaf / f"{split}_predictions.npz"
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["label_names"] = np.array(data["labels"])
        np.savez_compressed(path, **arrays)
    result = exporter.summarize(output, Path("fixture"), package=False)
    assert result["completed_trainings"] == 1
    assert len(result["records"]) == 4
    assert all("mfp_detection" not in row["metrics"] for row in result["records"])
    assert all(row["task"] == "mtp15" for row in result["records"])
