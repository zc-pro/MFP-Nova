import json
from zipfile import ZipFile

import numpy as np

from scripts.paper_repro.package_paper_history import package


def test_history_keeps_predictions_and_reports_without_large_caches_or_smoke(tmp_path):
    projects = tmp_path / "projects"
    root = projects / "reproduction/therapep_runs/imfp_therapep48/training/seed42_epochs100"
    root.mkdir(parents=True)
    (root / "comparison.json").write_text(json.dumps({"task": "therapep48"}))
    (root / "model.bin").write_bytes(b"not a real model, omitted")
    np.savez(root / "test_predictions.npz", targets=[[1]], probabilities=[[.8]], row_id=[17])
    (root.parent / "seed42_epochs1").mkdir()
    (root.parent / "seed42_epochs1/comparison.json").write_text("{}")
    feature = root.parents[1] / "features"
    feature.mkdir()
    np.savez(feature / "test_predictions.npz", targets=[[1]], probabilities=[[.9]])
    old_zip = projects / "MFP-Nova/runs/theraset_all_therapep49.zip"
    old_zip.parent.mkdir(parents=True)
    with ZipFile(old_zip, "w") as old:
        old.writestr("task/model/test.json", "{}")
        old.writestr("task/model/best.pt", b"omitted weight")
        old.writestr("task/features/test.json", "{}")
    archive = package(projects, tmp_path / "download")
    with ZipFile(archive) as z:
        names = z.namelist()
        assert any(name.endswith("test_predictions.npz") for name in names)
        assert any(name.endswith("comparison.json") for name in names)
        assert not any("model.bin" in name or "seed42_epochs1/" in name or "/features/" in name for name in names)
        content = json.loads(z.read("contents.json"))
        assert content["missing_sources"]
        assert any(name.endswith("theraset_all_therapep49/task/model/test.json") for name in names)
        assert not any(name.endswith("best.pt") for name in names)
        assert str(old_zip) not in content["missing_sources"]
