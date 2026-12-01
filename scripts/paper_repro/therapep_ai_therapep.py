"""Train the author's five-CNN TheraPep-AI on the existing clustered splits."""
import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import types

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "src"))
from mfp_nova.metric_protocol import format_primary, protocol_description
from mfp_nova.metrics import evaluate_metrics
from mfp_nova.multimodal import function_projection
from mfp_nova.paper_benchmark import VALIDATED_TASKS, read_data, clustered_selection


def author_modules(repo):
    # Load the original data/model modules without importing the author's CLI,
    # diffusion tools or package metadata. No author source is copied or changed.
    name = "_paper_therapep_ai"
    package = types.ModuleType(name)
    package.__path__ = [str(repo / "src/therapep_ai")]
    sys.modules[name] = package
    return (importlib.import_module(f"{name}.data"),
            importlib.import_module(f"{name}.model"))


def prepare(task, root, output):
    data = read_data(root, task)
    output.mkdir(parents=True, exist_ok=False)
    info = {"model": "TheraPep-AI", "task": task, "data_root": str(root),
            "labels": data["labels"], "splits": {
                split: {"rows": int((data["splits"] == split).sum())}
                for split in ("train", "val", "test")}}
    (output / "task.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    scores = [model.predict_proba(x.to(device)).cpu().numpy() for x, _ in loader]
    return np.concatenate(scores)


def train(repo, output, seed, epochs, batch_size, device_name, limit=0, metric_suite="traditional5"):
    info = json.loads((output / "task.json").read_text(encoding="utf-8"))
    data = read_data(Path(info["data_root"]), info["task"])
    native_data, native_model = author_modules(repo)
    result = output / "training" / f"seed{seed}_epochs{epochs}"
    result.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(device_name)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    indices = {split: np.flatnonzero(data["splits"] == split)
               for split in ("train", "val", "test")}
    if limit:
        indices = {split: selected[:limit] for split, selected in indices.items()}
    loaders = {}
    for split, selected in indices.items():
        dataset = native_data.PeptideDataset(
            data["sequences"][selected].tolist(), data["y"][selected].astype(np.float32),
            max_length=80, enhanced=True, random_position=split == "train",
            periodic=split == "train")
        loaders[split] = DataLoader(dataset, batch_size=batch_size, shuffle=split == "train",
                                    num_workers=0, pin_memory=False)
    hparams = {"num_labels": len(info["labels"]), "input_dim": 34,
               "embedding_dim": 64, "num_filters": 128, "kernel_sizes": (3, 5, 7, 9),
               "fc_dims": (1024, 512), "dropout": 0.1, "max_length": 80,
               "circular_padding": True}
    model = native_model.MultiModel(model_type="cnn", n_models=5, **hparams).to(device)
    support = data["y"][indices["train"]].sum(0)
    pos_weight = np.sqrt((len(indices["train"]) - support) / np.maximum(support, 1)).clip(0, 2)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    settings = {**info, "seed": seed, "epochs": epochs, "batch_size": batch_size,
                "ensemble_members": 5, "model_hparams": hparams,
                "optimizer": "AdamW lr=1e-3 weight_decay=1e-5",
                "scheduler": "ReduceLROnPlateau on primary Val metric; factor=0.5 patience=5",
                "loss": "mean of five independent BCEWithLogitsLoss; sqrt pos_weight capped at 2",
                "pos_weight": pos_weight.tolist(), "max_length": 80, "precision": "fp32",
                "train_position": "random circular shift; Val/Test left-aligned",
                "ensemble_prediction": "mean of member sigmoid probabilities",
                "patience": 10, "metric_protocol": protocol_description(metric_suite, "global"),
                "cohort_limit_per_split": limit, "smoke_test": bool(limit),
                "upstream_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                "project_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip(),
                "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                "cuda": torch.version.cuda, "numpy": np.__version__,
                                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}}
    (result / "config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(json.dumps(settings, indent=2), flush=True)
    start = time.monotonic()
    best_key, stale = None, 0
    val_y = data["y"][indices["val"]]
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.compute_loss(x, y, criterion)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite TheraPep-AI loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)
        val_p = predict(model, loaders["val"], device)
        key, threshold, metrics = clustered_selection(val_y, val_p, metric_suite)
        improved = best_key is None or key > best_key
        if improved:
            best_key, stale = key, 0
            best_epoch, best_threshold = epoch, float(threshold)
            torch.save(model.state_dict(), result / "best.pt")
        else:
            stale += 1
        record = {"epoch": epoch, "train_loss": total_loss / len(indices["train"]),
                  "threshold": float(threshold), "validation_traditional5": metrics,
                  "best_epoch": best_epoch, "seconds": time.monotonic() - start}
        with (result / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"Epoch {epoch}/{epochs} train_loss={record['train_loss']:.6f} "
              f"Val suite={metric_suite} threshold={threshold:.2f} {format_primary('traditional5', metrics)} "
              f"best={best_epoch} patience={stale}/10", flush=True)
        scheduler.step(key[0])
        if stale >= 10:
            break
    model.load_state_dict(torch.load(result / "best.pt", map_location=device, weights_only=True))
    reports = {}
    projection = function_projection(info["labels"], info["task"])
    # Test inference occurs only after selection has finished.
    for split in ("val", "test"):
        selected = indices[split]
        p = predict(model, loaders[split], device)
        y = data["y"][selected]
        np.savez_compressed(result / f"{split}_predictions.npz", targets=y, probabilities=p,
                            predicted=p >= best_threshold, thresholds=best_threshold,
                            row_id=data["rows"][selected], row_ids=data["rows"][selected], ids=data["ids"][selected],
                            label_names=np.array(info["labels"]))
        reports[split] = evaluate_metrics(y, p, best_threshold, support, projection)
    summary = {**settings, "best_epoch": best_epoch, "epochs_completed": epoch,
               "threshold": best_threshold, "elapsed_seconds": time.monotonic() - start,
               "test_rows": len(indices["test"]), "full_validation": reports["val"],
               "full_test": reports["test"], "traditional5": {
                   key: reports["test"][key] for key in
                   ("accuracy", "precision", "coverage", "absolute_true", "absolute_false")}}
    (result / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Completed. Results: {result}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument("--task", choices=VALIDATED_TASKS, default="fine39")
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data/therapeutic_2025_v2")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--metric-suite", choices=("traditional5", "jaccard"), default="traditional5")
    parser.add_argument("--limit-per-split", type=int, default=0,
                        help="Short training check only; 0 uses the full cohort")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.task, args.data_root.resolve(), args.output.resolve())
    else:
        train(args.repo.resolve(), args.output.resolve(), args.seed, args.epochs,
              args.batch_size, args.device, args.limit_per_split, args.metric_suite)


if __name__ == "__main__":
    main()
