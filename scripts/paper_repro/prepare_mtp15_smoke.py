"""Select a common class-covering MTP15 subset for a pipeline check, not performance."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from mfp_nova.data import PeptideData


def choose(data, split, count, rng):
    pool = data.indices(split)
    if count < len(data.labels):
        raise ValueError("Use at least 15 rows per split for this check")
    # Include a long peptide to exercise input-length handling without losing rows.
    selected = [int(max(pool, key=lambda i: len(data.sequences[i])))]
    uncovered = ~data.y[selected].any(0)
    for i in rng.permutation(pool):
        if (data.y[i].astype(bool) & uncovered).any() and int(i) not in selected:
            selected.append(int(i))
            uncovered &= ~data.y[i].astype(bool)
        if not uncovered.any():
            break
    for i in rng.permutation(pool):
        if len(selected) >= count:
            break
        if int(i) not in selected:
            selected.append(int(i))
    if uncovered.any() or len(selected) != count:
        raise ValueError(f"Cannot construct requested class-covering {split} subset")
    return np.array(sorted(selected))


def prepare(source, output, seed=42, train_rows=64, eval_rows=32):
    data = PeptideData(source, "mtp15")
    rng = np.random.default_rng(seed)
    selected = np.concatenate([choose(data, s, train_rows if s == "train" else eval_rows, rng)
                               for s in ("train", "val", "test")])
    output.mkdir(parents=True, exist_ok=False)
    root = output / "data/mtp15"
    (root / "arrays").mkdir(parents=True)
    (root / "tracks/mtp15").mkdir(parents=True)
    for relative in ("arrays/sequences.npz", "arrays/structure_primary.npz", "tracks/mtp15/dataset.npz"):
        with np.load(source / relative) as z:
            arrays = {k: z[k] if k == "label_names" else z[k][selected] for k in z.files}
        np.savez_compressed(root / relative, **arrays)
    info = {"version_date": datetime.now().date().isoformat(), "task": "mtp15", "smoke_test": True,
            "source": str(source.resolve()), "seed": seed,
            "splits": {s: int((data.splits[selected] == s).sum()) for s in ("train", "val", "test")},
            "selection": "class-covering subset; includes longest sequence in each split; not representative performance",
            "cluster_id_semantics": "exact sequence only, not homology clustering"}
    (root / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (root / "README.md").write_text("# MTP15 smoke input\n\n128 selected rows, 15 original labels. "
        "Original row_id, ID, labels and split identity retained. No performance claim.\n", encoding="utf-8")
    (root / "tracks/mtp15/labels.json").write_text(json.dumps({"labels": data.labels}, indent=2), encoding="utf-8")
    archive = output / "mtp15_smoke_inputs.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for p in root.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(output))
    print(json.dumps(info, indent=2))
    print(f"Archive: {archive.resolve()}")
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="Prepared full MTP15 root")
    p.add_argument("--output", type=Path, default=PROJECT / "runs" / f"mtp15_smoke_inputs_{datetime.now():%Y%m%d_%H%M%S}")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    prepare(args.source, args.output, args.seed)


if __name__ == "__main__":
    main()
