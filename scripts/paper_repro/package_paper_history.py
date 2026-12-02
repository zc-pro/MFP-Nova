"""Package existing historical paper results for download; omit weights and feature caches."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

PROJECT = Path(__file__).resolve().parents[2]
EXCLUDE_DIRS = {".git", "__pycache__", "features", "pretrained", "ss2", "texture", "data", "datasets", "cache", "cache_patches"}


def result_file(path):
    if path.suffix.lower() in {".json", ".jsonl", ".csv", ".tsv", ".log", ".txt", ".yaml", ".yml", ".md"}:
        return True
    if path.suffix.lower() == ".npz":
        if any(s in path.stem.lower() for s in ("pred", "prob", "logit")):
            return True
        # Inspect member names only, not large feature values or arbitrary pickles.
        with ZipFile(path) as z:
            keys = {Path(name).stem for name in z.namelist()}
        return {"targets", "probabilities"} <= keys or bool(keys & {"y_true", "y_pred", "y_prob", "logits"})
    return path.suffix.lower() == ".npy" and any(s in path.stem.lower() for s in ("pred", "prob", "logit", "target", "label"))


def short_run(folder):
    if "smoke" in folder.name.lower() or re.search(r"(?:^|_)epochs[12](?:_|$)", folder.name):
        return True
    report = folder / "comparison.json"
    if report.is_file():
        info = json.loads(report.read_text(encoding="utf-8"))
        return bool(info.get("smoke_test") or info.get("limit_per_split")
                    or info.get("cohort_limit_per_split") or "smoke" in info.get("performance_scope", ""))
    return False


def package(projects, output):
    reproduction = projects / "reproduction"
    sources = [reproduction / "results", reproduction / "therapep_runs",
               reproduction / "clustered_runs/traditional5_seed42_20261112_115430",
               projects / "MFP-Nova/runs/theraset_therapep48_s42_20261118_004859_v100",
               projects / "MFP-Nova/runs/analysis/therapep_comparison_20261031"]
    for code in sorted(projects.glob("MFP-Nova*")):
        sources.extend(sorted((code / "runs").glob("*therapep*")))
    for author in ("TPpred-LE", "METFAN", "SA-MTP", "AMCL", "iMFP-LG"):
        for name in ("res", "result", "results", "logs"):
            p = reproduction / author / name
            if p.is_dir():
                sources.append(p)
    sources = list(dict.fromkeys(sources))
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "paper_all_results.zip"
    entries, seen, missing = [], set(), []
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for source in sources:
            if not source.is_dir():
                missing.append(str(source))
                continue
            count = 0
            for folder, dirs, files in os.walk(source, followlinks=False):
                folder = Path(folder)
                if short_run(folder):
                    dirs[:] = []
                    continue
                dirs[:] = [name for name in dirs if name not in EXCLUDE_DIRS and not name.startswith("psipred_")]
                for name in sorted(files):
                    p = folder / name
                    if p in seen or not p.is_file() or not result_file(p):
                        continue
                    seen.add(p)
                    z.write(p, Path("history") / p.relative_to(projects))
                    count += 1
            entries.append({"source": str(source), "files": count})
            print(f"{count:5d} files: {source}", flush=True)
        current = sorted(projects.glob("MFP-Nova-mtp15-full-*/runs/paper_results_*/paper_results.zip"), key=lambda p: p.parent.name)
        if current:
            z.write(current[-1], "current_25_trainings/paper_results.zip", compress_type=ZIP_STORED)
            entries.append({"source": str(current[-1]), "files": 1})
        else:
            missing.append("current 25-training paper_results.zip; run collect_paper_results.py first")
        index = {"sources": entries, "missing_sources": missing,
                 "scope": "original paper reproduction; historical TheraPep retraining; original major15/fine39; available TheraSet/TheraPep references; current v2/MTP15 archive",
                 "omitted": "checkpoints, feature/PLM caches, raw datasets, explicitly marked smoke runs",
                 "note": "Existing results copied without recomputing or relabeling metrics. Missing paths/files are not measured results. Historical logs can contain embedded short-run messages; use final task reports for performance."}
        z.writestr("contents.json", json.dumps(index, ensure_ascii=False, indent=2))
    (output / "contents.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    for path in missing:
        print(f"NOT FOUND: {path}", flush=True)
    print(f"\nDownload: {archive}\nSize: {archive.stat().st_size / 1024**2:.1f} MiB", flush=True)
    return archive


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--projects", type=Path, default=Path.home() / "wuzhencheng/projects")
    p.add_argument("--output", type=Path, default=PROJECT / "runs" / f"paper_history_download_{datetime.now():%Y%m%d_%H%M%S}")
    args = p.parse_args()
    package(args.projects.resolve(), args.output.resolve())
