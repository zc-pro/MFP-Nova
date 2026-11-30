"""Build standalone therapeutic_2025_v2 dataset with self-describing hierarchical fine39 names.

Naming rule (lossless 1-to-1 rename preserving exact row_id, cluster_id, splits, and Y):
- Pure leaf families (no fine39 subtypes below them): named directly after parent family
  (antifungal, antihypertensive, antioxidant, thrombolytic; no '__unknown' suffix).
- Multi-child families & super-root: coarse unspecified terminal -> '<parent>__unknown',
  specific subtypes -> '<parent>__<original_subtype_name>'.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

V1_TO_V2_LABEL_MAP = {
    "analgesic": "neuropeptide__analgesic",
    "anti_gram+": "antibacterial__anti_gram+",
    "anti_gram_": "antibacterial__anti_gram_",
    "antiangiogenesis": "anticancer__antiangiogenesis",
    "antibacterial__unknown": "antibacterial__unknown",
    "antibreastcancer": "anticancer__antibreastcancer",
    "anticancer__unknown": "anticancer__unknown",
    "anticervicalcancer": "anticancer__anticervicalcancer",
    "anticoloncancer": "anticancer__anticoloncancer",
    "antifungal__unknown": "antifungal",
    "antihcv": "antiviral__antihcv",
    "antihiv": "antiviral__antihiv",
    "antihsv": "antiviral__antihsv",
    "antihypertensive__unknown": "antihypertensive",
    "antiinflammatory": "immunoactive__antiinflammatory",
    "antilungcancer": "anticancer__antilungcancer",
    "antimicrobial__unknown": "antimicrobial__unknown",
    "antioxidant__unknown": "antioxidant",
    "antiparasitic__unknown": "antiparasitic__unknown",
    "antiplasmodial": "antiparasitic__antiplasmodial",
    "antiprostatecancer": "anticancer__antiprostatecancer",
    "antisars": "antiviral__antisars",
    "antiskincancer": "anticancer__antiskincancer",
    "antitrypanosomic": "antiparasitic__antitrypanosomic",
    "antiviral__unknown": "antiviral__unknown",
    "blood_brain_barrier_penetrating": "drug_delivery__blood_brain_barrier_penetrating",
    "cell_communication__unknown": "cell_communication__unknown",
    "cell_penetrating": "drug_delivery__cell_penetrating",
    "glucose_metabolism": "metabolic_regulatory__glucose_metabolism",
    "growth_regeneration__unknown": "growth_regeneration__unknown",
    "growth_regulatory": "growth_regeneration__growth_regulatory",
    "immunoactive__unknown": "immunoactive__unknown",
    "lipid_metabolism": "metabolic_regulatory__lipid_metabolism",
    "metabolic_regulatory__unknown": "metabolic_regulatory__unknown",
    "neuropeptide__unknown": "neuropeptide__unknown",
    "opioid": "neuropeptide__opioid",
    "quorum_sensing": "cell_communication__quorum_sensing",
    "thrombolytic__unknown": "thrombolytic",
    "tumor_homing": "drug_delivery__tumor_homing",
}


def map_v1_to_v2_labels(v1_labels):
    """Deterministically rename v1 fine39 labels to v2 hierarchical names, preserving index order."""
    missing = [name for name in v1_labels if name not in V1_TO_V2_LABEL_MAP]
    if missing:
        raise ValueError(f"Unexpected v1 fine39 label(s): {missing}")
    v2_labels = [V1_TO_V2_LABEL_MAP[name] for name in v1_labels]
    if len(set(v2_labels)) != len(v1_labels):
        raise ValueError("Duplicate v2 label name generated")
    return v2_labels


def build_v2_dataset(source_root, output_root, overwrite=False):
    src = Path(source_root)
    dst = Path(output_root)
    if not (src / "tracks/fine39/dataset.npz").exists():
        raise FileNotFoundError(f"Source dataset not found: {src}")
    if dst.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {dst} (pass --overwrite to rebuild)")
        shutil.rmtree(dst)

    (dst / "arrays").mkdir(parents=True, exist_ok=True)
    (dst / "tracks/major15").mkdir(parents=True, exist_ok=True)
    (dst / "tracks/fine39").mkdir(parents=True, exist_ok=True)
    (dst / "config").mkdir(parents=True, exist_ok=True)

    # Copy shared immutable arrays & metadata (preserve version_date so PLM caches stay compatible).
    for fn in ("records.csv", "symbolic_sequences.jsonl"):
        shutil.copy2(src / fn, dst / fn)
    for p in (src / "arrays").glob("*.npz"):
        shutil.copy2(p, dst / "arrays" / p.name)
    for p in (src / "tracks/major15").iterdir():
        if p.is_file():
            shutil.copy2(p, dst / "tracks/major15" / p.name)

    with np.load(src / "tracks/fine39/dataset.npz", allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    v1_labels = payload["label_names"].tolist()
    v2_labels = map_v1_to_v2_labels(v1_labels)
    rename_map = dict(zip(v1_labels, v2_labels))
    payload["label_names"] = np.asarray(v2_labels, dtype=str)
    np.savez_compressed(dst / "tracks/fine39/dataset.npz", **payload)

    v1_labels_json = json.loads((src / "tracks/fine39/labels.json").read_text(encoding="utf-8"))
    v2_labels_json = {
        **v1_labels_json,
        "labels": v2_labels,
        "schema": "fine39_hierarchical_v2",
        "v1_to_v2_label_map": rename_map,
    }
    (dst / "tracks/fine39/labels.json").write_text(
        json.dumps(v2_labels_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Rewrite tracks/fine39/class_distribution.csv with v2 names
    with (src / "tracks/fine39/class_distribution.csv").open(encoding="utf-8-sig", newline="") as fin:
        rows = list(csv.DictReader(fin))
        fieldnames = list(rows[0].keys())
    for row in rows:
        if row["label"] in rename_map:
            row["label"] = rename_map[row["label"]]
    with (dst / "tracks/fine39/class_distribution.csv").open("w", encoding="utf-8-sig", newline="") as fout:
        writer = csv.DictWriter(fout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ret_src = json.loads((src / "config/retained39_labels.json").read_text(encoding="utf-8"))
    ret_dst = {
        "labels": v2_labels,
        "fixed_definition": True,
        "v1_to_v2_label_map": rename_map,
        "omitted47_labels": ret_src["omitted47_labels"],
        "naming_rule": (
            "Pure leaf families omit '__unknown'; multi-child families use '<parent>__unknown' "
            "or '<parent>__<subtype>'."
        ),
    }
    (dst / "config/retained39_labels.json").write_text(
        json.dumps(ret_dst, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    manifest["dataset"] = dst.name
    manifest["source_dataset"] = str(src)
    manifest["label_schema"] = "fine39_hierarchical_v2"
    (dst / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lines = [
        f"# {dst.name} 数据集说明",
        "",
        f"基于 `{src}` 构建，保持全部样本、同源簇划分、`row_id`、模态特征与 `0/1` 监督矩阵不变，仅按统一两级层次规范重命名 `fine39` 类别：",
        "- **纯单层叶子家族**（无亚类）：直接以父类命名（去掉冗余 `__unknown`）：`antifungal`、`antihypertensive`、`antioxidant`、`thrombolytic`。",
        "- **多子类分支家族 & 总根**：未测定亚类终端保留 `<parent>__unknown`，具体亚类统一命名为 `<parent>__<subtype>`。",
        "",
        "| Idx | 原标签名 (`therapeutic_2025`) | 新标签名 (`therapeutic_2025_v2`) |",
        "|---:|---|---|",
    ]
    for idx, (old_nm, new_nm) in enumerate(zip(v1_labels, v2_labels)):
        lines.append(f"| {idx} | `{old_nm}` | `{new_nm}` |")
    (dst / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"output": str(dst), "labels": v2_labels, "rename_map": rename_map}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="data/therapeutic_2025")
    parser.add_argument("--output", default="data/therapeutic_2025_v2")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    res = build_v2_dataset(args.source, args.output, overwrite=args.overwrite)
    print(f"[DONE] Built {res['output']} with {len(res['labels'])} hierarchical fine39 labels.", flush=True)


if __name__ == "__main__":
    main()
