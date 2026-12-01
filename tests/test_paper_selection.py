"""Check fixed-0.5 selection, checkpoint ties, and task runner propagation."""
import sys

import numpy as np
import pytest
import torch

from mfp_nova import paper_benchmark as benchmark
from mfp_nova.metrics import evaluate_metrics
from scripts.paper_repro import run_clustered as runner


def test_jaccard_uses_all_four_fixed_threshold_metrics(monkeypatch):
    y = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 0]])
    p = np.array([[.8, .3, .2], [.6, .7, .8], [.5, .1, .1]])
    def forbidden_fit(*_):
        raise AssertionError("jaccard must not search thresholds")
    monkeypatch.setattr(benchmark, "traditional5_selection", forbidden_fit)
    key, threshold, _ = benchmark.clustered_selection(y, p, "jaccard")
    metrics = evaluate_metrics(y, p, threshold=.5)
    assert threshold == .5
    assert key == tuple(metrics[k] for k in
                        ("sample_jaccard", "sample_precision", "sample_recall", "micro_recall"))


def test_same_key_keeps_earlier_checkpoint(tmp_path):
    model = torch.nn.Linear(1, 1, bias=False)
    y, p = np.array([[1, 0], [0, 1]]), np.array([[.9, .1], [.1, .9]])
    best = benchmark.BestTraditional5(tmp_path / "best.pt", "jaccard")
    with torch.no_grad():
        model.weight.fill_(1)
    assert best.update(1, model, y, p)
    with torch.no_grad():
        model.weight.fill_(2)
    assert not best.update(2, model, y, p)
    best.restore(model)
    assert best.epoch == 1 and best.threshold == .5
    assert model.weight.item() == 1


def test_traditional5_default_is_unchanged():
    y = np.array([[1, 1], [0, 1]])
    p = np.array([[.7, .3], [.1, .4]])
    assert benchmark.clustered_selection(y, p) == benchmark.traditional5_selection(y, p)


@pytest.mark.parametrize("model", list(runner.MODELS))
def test_runner_passes_selection_suite_to_each_training(model, tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(runner, "run", lambda *args: commands.append(args))
    monkeypatch.setattr(sys, "argv", ["run_clustered.py", model, "--paper-root", str(tmp_path / "repos"),
                                     "--output", str(tmp_path / "run"), "--metric-suite", "jaccard"])
    runner.main()
    training = [args for args in commands if len(args) > 1 and args[1] == "train"]
    assert len(training) == 2
    assert all(args[args.index("--metric-suite") + 1] == "jaccard" for args in training)


def test_metfan_cache_skips_feature_extraction(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(runner, "run", lambda *args: commands.append(args))
    monkeypatch.setattr(sys, "argv", ["run_clustered.py", "METFAN", "--paper-root", str(tmp_path / "repos"),
                                     "--output", str(tmp_path / "run"), "--metric-suite", "jaccard",
                                     "--metfan-feature-source", str(tmp_path / "old/METFAN")])
    runner.main()
    assert [args[1] for args in commands] == ["prepare", "train", "prepare", "train"]
    assert all("--feature-source" in args for args in commands if args[1] == "train")


def test_metfan_rejects_different_cached_sequences(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from scripts.paper_repro import metfan_therapep as metfan
    output, source = tmp_path / "new", tmp_path / "old"
    output.mkdir()
    (output / "task.json").write_text(json.dumps({"task": "fine39"}))
    for folder, sequence in ((output, "ACD"), (source, "ACE")):
        (folder / "data/train").mkdir(parents=True)
        (folder / "data/train/train.txt").write_text(">100\n" + sequence + "\n")
    monkeypatch.setattr(metfan.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=0))
    with pytest.raises(ValueError, match="feature inputs or row order differ"):
        metfan.train(tmp_path / "repo", output, 42, metric_suite="jaccard", feature_source=source)
