"""Run one reproduced method on major15/fine39 with explicit Validation selection."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


KIT = Path(__file__).resolve().parent
PROJECT = KIT.parents[1]
MODELS = {"METFAN": "metfan", "iMFP-LG": "imfp", "AMCL": "amcl", "SA-MTP-single": "sa_mtp",
          "TheraPep-AI": "therapep_ai"}
TASKS = ("major15", "fine39", "mtp15")


def run(script, *args):
    subprocess.run([sys.executable, "-u", str(KIT / script), *map(str, args)], check=True)


def mark_smoke(output, data):
    manifest = data / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")).get("smoke_test"):
        for path in output.glob("*/training/**/comparison.json"):
            report = json.loads(path.read_text(encoding="utf-8"))
            report.update(smoke_test=True, performance_scope="short pipeline check; not model performance")
            path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--paper-root", type=Path, default=os.environ.get("PAPER_ROOT"))
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data/therapeutic_2025")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["major15", "fine39"])
    parser.add_argument("--metric-suite", choices=("traditional5", "jaccard"), default="traditional5")
    parser.add_argument("--epochs", type=int, help="Override the author's maximum training schedule")
    parser.add_argument("--ss2-source", type=Path, help="SA-MTP-single SS2 files from the major15 query export")
    parser.add_argument("--sa-feature-source", type=Path,
                        help="Completed SA-MTP output; reuse sequence-only ESM2/SS2/graphs, never weights")
    parser.add_argument("--psipred-prefix", type=Path,
                        default=Path.home() / ".conda/envs/repro-features")
    parser.add_argument("--metfan-feature-source", type=Path,
                        help="Existing METFAN model output containing major15/fine39 feature caches")
    args = parser.parse_args()
    if args.paper_root is None:
        parser.error("Pass --paper-root or set PAPER_ROOT")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    root = args.paper_root.resolve()
    data = args.data_root.resolve()
    output = args.output.resolve() / args.model
    script = f"{MODELS[args.model]}_therapep.py"
    train_args = ["--seed", args.seed, "--metric-suite", args.metric_suite]
    if args.epochs is not None:
        train_args.extend(["--epochs", args.epochs])

    if args.model == "SA-MTP-single":
        repo = root / "SA-MTP"
        shared = output / args.tasks[0]
        query_source = output / f"{args.tasks[0]}_inputs"
        feature_source = args.sa_feature_source.resolve() if args.sa_feature_source else None
        if feature_source is not None:
            query_source = Path(json.loads((feature_source / "task.json").read_text(encoding="utf-8"))["input"])
        for task in args.tasks:
            inputs = output / f"{task}_inputs"
            query_args = [] if inputs == query_source else ["--query-source", query_source]
            run("structure_inputs.py", "--task", task, "--data-root", data, "--output", inputs, *query_args)
            run(script, "prepare", "--repo", repo, "--input", inputs, "--output", output / task)
        if feature_source is None:
            if args.ss2_source is None:
                run(script, "ss2", "--repo", repo, "--output", shared,
                    "--psipred-prefix", args.psipred_prefix)
            else:
                shutil.copytree(args.ss2_source, shared / "ss2")
            run(script, "features", "--repo", repo, "--output", shared, "--esm2",
                root / "pretrained/esm2_t33_650M_UR50D")
            run(script, "graphs", "--repo", repo, "--output", shared)
        for task in args.tasks:
            source = feature_source or shared
            feature_args = [] if output / task == source else ["--feature-source", source]
            if args.epochs is not None and args.epochs <= 2:
                feature_args += ["--warmup-epochs", 1]
            run(script, "train", "--repo", repo, "--output", output / task, *train_args, *feature_args)
        mark_smoke(output, data)
        return

    repo = root / ("tq-therapep-ai" if args.model == "TheraPep-AI" else args.model)
    for task in args.tasks:
        run_dir = output / task
        prepare_args = ["--seed", args.seed] if args.model == "AMCL" else []
        run(script, "prepare", "--repo", repo, "--task", task, "--data-root", data,
            "--output", run_dir, *prepare_args)
        if args.model == "METFAN":
            if args.metfan_feature_source:
                run(script, "train", "--repo", repo, "--output", run_dir, *train_args,
                    "--feature-source", args.metfan_feature_source.resolve() / task)
                continue
            run(script, "features", "--repo", repo, "--output", run_dir,
                "--esm2", root / "pretrained/esm2_t33_650M_UR50D",
                "--prott5", root / "pretrained/prot_t5_xl_half_uniref50-enc")
        run(script, "train", "--repo", repo, "--output", run_dir, *train_args)
    mark_smoke(output, data)


if __name__ == "__main__":
    main()
