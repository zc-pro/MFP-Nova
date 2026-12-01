import csv
import json

import numpy as np

from mfp_nova.data import PeptideData
from mfp_nova.multimodal import backbone_inputs, function_projection
from scripts.prepare_literature_inputs import prepare_benchmark, reserve_validation


def test_prepared_rows_keep_published_test_identity_and_labels(tmp_path):
    source = tmp_path / "source"
    (source / "splits").mkdir(parents=True)
    with (source / "samples.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "sequence", "A", "B"])
        for i in range(40):
            writer.writerow([f"id{i}", "AC" + "DEFGHIKLMNPQRSTVWY"[i // 17] + "DEFGHIKLMNPQRSTVWY"[i % 17], i % 2, 1 - i % 2])
        writer.writerow(["test1", "kJ13", 1, 0])
    with (source / "splits/published.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id", "split", "source_row"])
        for i in range(40):
            writer.writerow([f"id{i}", "train", i])
        writer.writerow(["test1", "test", 0])
    output = tmp_path / "prepared"
    report = prepare_benchmark(source, output, "mftp21", "published", 42, .1)
    data = PeptideData(output, "mftp21")
    assert np.issubdtype(data.clusters.dtype, np.integer)
    test = data.indices("test")
    assert data.ids[test].tolist() == ["test1"]
    assert data.raw_sequences[test].tolist() == ["kJ13"]
    assert data.sequences[test].tolist() == ["KXXX"]
    assert data.y[test].tolist() == [[1, 0]]
    assert len(data.indices("train")) + len(data.indices("val")) == 40
    assert report["zero_positive_labels"]["val"] == []
    assert json.loads((output / "manifest.json").read_text())["unknown_X_rows"] == 1


def test_validation_does_not_use_test_labels_and_keeps_duplicate_groups():
    sequences = np.array([f"s{i // 2}" for i in range(60)] + ["heldout"])
    y = np.array([[i % 2, 1] for i in range(61)])
    split = np.array(["train"] * 60 + ["test"], dtype="U5")
    first = reserve_validation(sequences, y, split.copy(), 42, .2)
    y[-1] = 0
    second = reserve_validation(sequences, y, split.copy(), 42, .2)
    assert np.array_equal(first, second)
    assert first[-1] == "test"
    assert not set(sequences[first == "train"]) & set(sequences[first == "val"])


def test_unknown_residue_is_retained_without_fabricated_function_axes():
    sample = backbone_inputs("AXC")
    assert sample["aa"].tolist() == [1, 0, 2]
    assert sample["mask"].tolist() == [True, True, True]
    for task in ("mtp15", "mftp21", "mfbp5"):
        assert function_projection(["AMP", "ABP"], task) is None
