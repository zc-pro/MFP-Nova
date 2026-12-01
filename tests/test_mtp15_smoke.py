import json
import sys

import numpy as np
import pytest

from scripts.paper_repro import run_clustered as runner
from scripts.paper_repro.metfan_therapep import prepare as prepare_metfan
from mfp_nova.data import PeptideData
from mfp_nova.paper_benchmark import read_data


def make_data(root):
    (root / "arrays").mkdir(parents=True)
    (root / "tracks/mtp15").mkdir(parents=True)
    n = 6
    rows = np.arange(100, 106)
    seq = np.array(["ACDE", "A" * 100, "ACDF", "C" * 80, "ACDG", "D" * 70])
    np.savez(root / "arrays/sequences.npz", row_id=rows, ID=np.array([f"id{i}" for i in rows]),
             canonical_backbone=seq, raw_sequence=seq, canonical_available=np.ones(n, bool),
             D_annotation_mask=np.zeros((n, 100), bool))
    splits = np.array(["train", "train", "val", "val", "test", "test"])
    np.savez(root / "tracks/mtp15/dataset.npz", row_id=rows, Y=np.ones((n, 15), np.uint8),
             label_names=np.array([f"label{i}" for i in range(15)]), split=splits,
             cluster_id=np.arange(n), is_augmented=np.zeros(n, bool), row_in_scope=np.ones(n, bool),
             train_original_mask=splits == "train", val_original_mask=splits == "val",
             test_original_mask=splits == "test", train_aug_mask=np.zeros(n, bool))
    (root / "manifest.json").write_text(json.dumps({"smoke_test": True}))


def test_metfan_keeps_long_heldout_rows_and_label_order(tmp_path):
    root = tmp_path / "input"
    make_data(root)
    output = tmp_path / "metfan"
    prepare_metfan("mtp15", root, output)
    info = json.loads((output / "task.json").read_text())
    for split in ("train", "val", "test"):
        assert info["splits"][split] == {"source_rows": 2, "retained_rows": 2, "truncated_rows": 1}
        lines = (output / f"data/{split}/{split}.txt").read_text().splitlines()
        assert len(lines) == 4 and max(map(len, lines[1::2])) == 50
        assert lines[0] == ">" + "1" * 15
    assert read_data(root, "mtp15")["rows"].tolist() == list(range(100, 106))


@pytest.mark.parametrize("model", list(runner.MODELS))
def test_mtp15_two_epoch_runner_propagation(tmp_path, monkeypatch, model):
    root = tmp_path / "input"
    root.mkdir()
    (root / "manifest.json").write_text(json.dumps({"smoke_test": True}))
    calls = []
    monkeypatch.setattr(runner, "run", lambda *args: calls.append(args))
    monkeypatch.setattr(sys, "argv", ["run_clustered.py", model, "--paper-root", str(tmp_path / "repos"),
        "--data-root", str(root), "--output", str(tmp_path / "out"), "--tasks", "mtp15",
        "--epochs", "2", "--metric-suite", "jaccard"])
    runner.main()
    train = [args for args in calls if args[1] == "train"]
    assert len(train) == 1
    command = train[0]
    assert command[command.index("--epochs") + 1] == 2
    assert command[command.index("--metric-suite") + 1] == "jaccard"
    if model == "SA-MTP-single":
        assert command[command.index("--warmup-epochs") + 1] == 1
