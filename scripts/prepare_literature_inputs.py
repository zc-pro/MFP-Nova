"""Prepare sequence-only author benchmarks without changing published Test membership.

MTP15/TheraPep48 retain published splits. MFTP21/MFBP5 reserve Validation
inside published Train, using iterative multilabel stratification of exact-sequence groups.
Install the small preparation dependency with: pip install -e '.[benchmarks]'.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

PROJECT = Path(__file__).resolve().parents[1]
AA = "ACDEFGHIKLMNPQRSTVWY"
SPLITS = ("train", "val", "test")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalize(sequence):
    return "".join(c if c in AA else "X" for c in sequence.upper())


def reserve_validation(sequences, targets, splits, seed, fraction):
    """Keep exact normalized sequence groups together; never fit on Test labels."""
    train = np.flatnonzero(splits == "train")
    groups = {}
    for i in train:
        groups.setdefault(sequences[i], []).append(i)
    members = list(groups.values())
    group_y = np.stack([targets[indices].max(0) for indices in members])
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
    _, val_groups = next(splitter.split(np.zeros((len(members), 1)), group_y))
    for group in val_groups:
        splits[members[group]] = "val"
    return splits


def prepare_benchmark(source, output, name, protocol, seed, fraction):
    samples = read_csv(source / "samples.csv")
    labels = list(samples[0])[2:]
    lookup = {row["sample_id"]: row for row in samples}
    membership = read_csv(source / "splits" / f"{protocol}.csv")
    records = [lookup[row["sample_id"]] for row in membership]
    raw = np.array([row["sequence"] for row in records])
    seq = np.array([normalize(s) for s in raw])
    ids = np.array([row["sample_id"] for row in records])
    y = np.array([[int(row[label]) for label in labels] for row in records], dtype=np.uint8)
    published = np.array([row["split"] for row in membership], dtype="U5")
    split = published.copy()
    if "val" not in split:
        split = reserve_validation(seq, y, split, seed, fraction)
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(seq[split == a]) & set(seq[split == b]):
            raise ValueError(f"Exact normalized sequence overlap in {name}: {a}/{b}")
    if not np.isin(y, (0, 1)).all() or not y.any(1).all():
        raise ValueError(f"Invalid source labels in {name}")
    output.mkdir(parents=True)
    arrays = output / "arrays"
    track = output / "tracks" / name
    arrays.mkdir()
    track.mkdir(parents=True)
    n, width = len(seq), max(map(len, seq))
    rows = np.arange(n, dtype=np.int64)
    tokens = np.zeros((n, width), dtype=np.uint8)
    for i, s in enumerate(seq):
        tokens[i, :len(s)] = [AA.index(c) + 1 if c in AA else 0 for c in s]
    np.savez_compressed(arrays / "sequences.npz", row_id=rows, ID=ids,
                        canonical_backbone=seq, raw_sequence=raw, canonical_available=np.ones(n, bool),
                        canonical_tokens=tokens, D_annotation_mask=np.zeros((n, width), bool))
    # Availability only: this is not a structure prediction or fabricated coordinates.
    np.savez_compressed(arrays / "structure_primary.npz", structure_available=np.zeros(n, bool))
    _, group_ids = np.unique(seq, return_inverse=True)
    np.savez_compressed(track / "dataset.npz", row_id=rows, Y=y, label_names=np.array(labels),
                        split=split, cluster_id=group_ids.astype(np.int64),
                        is_augmented=np.zeros(n, bool), row_in_scope=np.ones(n, bool),
                        train_original_mask=split == "train", val_original_mask=split == "val",
                        test_original_mask=split == "test", train_aug_mask=np.zeros(n, bool))
    (track / "labels.json").write_text(json.dumps({"labels": labels}, indent=2), encoding="utf-8")
    fields = ["row_id", "ID", "published_split", "source_row", "raw_sequence", "sequence", *labels]
    for s in SPLITS:
        exported = [{"row_id": int(i), "ID": ids[i], "published_split": published[i],
                     "source_row": membership[i]["source_row"], "raw_sequence": raw[i],
                     "sequence": seq[i], **{k: int(y[i, j]) for j, k in enumerate(labels)}}
                    for i in np.flatnonzero(split == s)]
        write_csv(output / f"{s}.csv", fields, exported)
    distribution = [{"label": k, **{s: int(y[split == s, j].sum()) for s in SPLITS}}
                    for j, k in enumerate(labels)]
    write_csv(track / "class_distribution.csv", ["label", *SPLITS], distribution)
    summary = {"task": name, "source": f"data/literature_consolidated/{source.name}",
               "source_protocol": protocol, "seed": seed,
               "validation": "published" if "val" in published else
                   f"iterative multilabel stratification of exact-sequence groups inside published Train; fraction={fraction}",
               "splits": {s: int((split == s).sum()) for s in SPLITS}, "labels": labels,
               "normalized_rows": int((raw != seq).sum()), "unknown_X_rows": int(sum("X" in s for s in seq)),
               "normalization": "uppercase, then replace unsupported characters by X; preserve raw_sequence; never infer D stereochemistry",
               "cluster_id_semantics": "exact normalized sequence only; NOT homology clusters",
               "test_membership": "all published Test rows and label order preserved",
               "length_range": [int(min(map(len, seq))), int(width)],
               "zero_positive_labels": {s: [k for j, k in enumerate(labels) if not y[split == s, j].any()] for s in SPLITS},
               "modality": "sequence only; no structure or chemical annotation supplied",
               "MFP_F1": "independent-function mapping not defined; do not substitute label-count F1"}
    (output / "manifest.json").write_text(json.dumps({"version_date": datetime.now().date().isoformat(), **summary}, indent=2), encoding="utf-8")
    (output / "README.md").write_text(
        f"# {name}\n\nSource protocol: {protocol}. {summary['validation']}. Seed {seed}.\n\n"
        "Published Test membership, source row identity and label order are retained. "
        "CSV sequence is the normalized model input; raw_sequence is unchanged. No truncation or augmentation. "
        "0 denotes an unannotated function, not experimentally established inactivity.\n\n"
        "Load using PeptideData(root, track). Exact-sequence cluster_id does not establish homology isolation. "
        "Structure availability is false; use a sequence-only model configuration. "
        "MFP-F1 requires a separate functional-axis definition. See manifest.json and class_distribution.csv.\n",
        encoding="utf-8")
    return summary


def prepare_therapep(source, output):
    import sys
    sys.path.insert(0, str(PROJECT / "src"))
    from mfp_nova.therapep import read_data, describe_data
    data = read_data(source, "therapep48")
    output.mkdir(parents=True)
    for name in ("train.csv", "val.csv", "test.csv", "labels.json"):
        shutil.copyfile(source / name, output / name)
    (output / "README.md").write_text(
        "# therapep48\n\nPublished positive-only 48-function cohort, including recovered positives. "
        "CSV rows, IDs, labels and all three splits copied unchanged. No synthetic negatives or therapeutic flag. "
        "Use PeptideData(root, 'therapep48'). No strict homology-isolation claim.\n", encoding="utf-8")
    return {"task": "therapep48", **describe_data(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT / "data/literature_consolidated")
    parser.add_argument("--therapep", type=Path, default=PROJECT / "data/therapep48")
    parser.add_argument("--output", type=Path, default=PROJECT / "runs" / f"literature_inputs_{datetime.now():%Y%m%d_%H%M%S}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=.1)
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for name, folder, protocol in (("mtp15", "MTP15", "published"),
                                   ("mftp21", "MFTP21", "published_raw")):
        results.append(prepare_benchmark(args.source / folder, args.output / "data" / name,
                                        name, protocol, args.seed, args.val_fraction))
    results.append(prepare_therapep(args.therapep, args.output / "data/therapep48"))
    results.append(prepare_benchmark(args.source / "MFBP5", args.output / "data/mfbp5",
                                    "mfbp5", "mfp_mfl_cleaned", args.seed, args.val_fraction))
    (args.output / "README.md").write_text(
        "# Literature sequence benchmarks\n\nPriority: MTP15, MFTP21, TheraPep48, cleaned MFBP5.\n\n"
        "Each data/<task> directory is an independent data root. Only MFTP21 and MFBP5 reserve "
        "Validation from published Train. Published Test membership is retained. Prepared inputs are "
        "sequence-only; PLM features and model training are not included. Do not initialize from a "
        "supervised therapeutic_2025 checkpoint without checking benchmark Test overlap.\n\n"
        "Recommended protocol: Val Jaccard@0.50 selects checkpoints; report Test@0.50 and "
        "Test using a global threshold fitted only on Val. Never choose protocol by Test performance.\n",
        encoding="utf-8")
    (args.output / "datasets.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    archive = args.output / "literature_sequence_inputs.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as zipped:
        for p in sorted((args.output / "data").rglob("*")):
            if p.is_file():
                zipped.write(p, p.relative_to(args.output))
        for name in ("README.md", "datasets.json"):
            zipped.write(args.output / name, name)
    for report in results:
        print(report["task"], report["splits"])
    print(f"Output: {args.output.resolve()}\nArchive: {archive.resolve()}")


if __name__ == "__main__":
    main()
