"""Export clean CIFAR-10 logits and reports from a finalized training run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.common.datasets import CLASS_NAMES, build_cifar10_loaders
from src.common.inference import load_model, predict_logits
from src.common.utils import save_logits, validate_logits
from src.training.train import atomic_write, get_device, write_history, write_json


def classification_metrics(logits, labels):
    """Return accuracy, class-averaged F1, and counts with true labels as rows."""
    predictions = logits.argmax(axis=1)
    classes = len(CLASS_NAMES)
    matrix = np.bincount(classes * labels + predictions, minlength=classes**2).reshape(classes, classes)
    correct = matrix.diagonal()
    denominator = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = np.divide(2 * correct, denominator, out=np.zeros(classes), where=denominator != 0)
    return float(correct.sum() / len(labels)), float(f1.mean()), matrix


def plot_reports(history, matrix, selected_epoch, curve_path, matrix_path):
    from matplotlib.figure import Figure

    curves = Figure(figsize=(9, 4), layout="constrained")
    epochs = [int(row["epoch"]) for row in history]
    for axis, metric in zip(curves.subplots(1, 2), ("loss", "accuracy")):
        axis.plot(epochs, [float(row[f"train_{metric}"]) for row in history], label="Train")
        axis.plot(epochs, [float(row[f"val_{metric}"]) for row in history], label="Validation")
        axis.axvline(selected_epoch, color="0.3", linestyle="--", label="Selected epoch")
        axis.set(xlabel="Epoch", ylabel=metric.capitalize())
        axis.legend(frameon=False)
    atomic_write(curve_path, lambda path: curves.savefig(path, format="png", dpi=160))

    confusion = Figure(figsize=(8, 7), layout="constrained")
    axis = confusion.subplots()
    image = axis.imshow(matrix, cmap="Blues")
    ticks = np.arange(len(CLASS_NAMES))
    axis.set(xlabel="Predicted class", ylabel="True class", title="CIFAR-10 test confusion matrix")
    axis.set_xticks(ticks, labels=CLASS_NAMES, rotation=45, ha="right")
    axis.set_yticks(ticks, labels=CLASS_NAMES)
    for row, column in np.ndindex(matrix.shape):
        count = matrix[row, column]
        axis.text(column, row, str(count), ha="center", va="center", fontsize=8,
                  color="white" if count > 0.55 * matrix.max() else "black")
    confusion.colorbar(image, ax=axis, label="Count")
    atomic_write(matrix_path, lambda path: confusion.savefig(path, format="png", dpi=160))


def evaluate(args):
    run_root = args.output_root if args.seed == 42 else args.output_root / f"seed{args.seed}"
    run_path = run_root / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run["seed"] != args.seed:
        raise ValueError("The training run seed does not match the requested seed.")
    checkpoint = Path(run["checkpoint"])
    lock = checkpoint.parent / f".seed{args.seed}.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        export_run(args, run_root, run_path, checkpoint)
    finally:
        lock.unlink()


def export_run(args, run_root, run_path, checkpoint):
    run = json.loads(run_path.read_text(encoding="utf-8"))
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != run["checkpoint_sha256"]:
        raise ValueError("The checkpoint SHA-256 does not match the finalized training run.")
    device = get_device(args.device)
    data = run["config"]["data"]
    data_root = args.data_root or Path(data["root"])
    loaders, split = build_cifar10_loaders(
        str(data_root), seed=args.seed, split_seed=data["split_seed"],
        train_size=data["train_size"], val_size=data["val_size"],
        batch_size=run["config"]["training"]["batch_size"], pin_memory=device.type == "cuda",
    )
    for name in ("train", "val"):
        saved_ids = np.load(run["split"][name], allow_pickle=False)
        if not np.array_equal(saved_ids, split[f"{name}_ids"]):
            raise ValueError(f"Current {name} IDs differ from the saved training split.")
    expected_ids = {"val": split["val_ids"], "test": np.arange(data["test_size"])}
    model = load_model(checkpoint, device)
    rows, inventory = [], {}
    with TemporaryDirectory(prefix=".evaluation-", dir=run_root) as temporary:
        for name in ("val", "test"):
            logits, labels, ids = validate_logits(*predict_logits(model, loaders[name], device))
            if not np.array_equal(ids, expected_ids[name]):
                raise ValueError(f"Unexpected CIFAR-10 {name} IDs or ordering.")
            accuracy, macro_f1, matrix = classification_metrics(logits, labels)
            rows.append({
                "seed": args.seed, "selected_epoch": run["selected_epoch"], "split": name,
                "examples": len(labels), "accuracy": accuracy, "macro_f1": macro_f1,
                "checkpoint_sha256": digest,
            })
            filename = f"{name}_logits.npz"
            save_logits(Path(temporary) / filename, logits, labels, ids)
            inventory[name] = {
                "path": str(run_root / filename), "dataset": "cifar10", "split": name,
                "count": len(labels), "checkpoint_sha256": digest,
            }
        for entry in inventory.values():
            path = Path(entry["path"])
            (Path(temporary) / path.name).replace(path)

    tables = args.result_root / "tables"
    baseline = tables / f"baseline_seed{args.seed}.csv"
    write_history(baseline, rows)
    confusion = [
        {"true_class": label, **dict(zip(CLASS_NAMES, row.tolist()))}
        for label, row in zip(CLASS_NAMES, matrix)
    ]
    write_history(tables / f"confusion_seed{args.seed}.csv", confusion)
    with (run_root / "history.csv").open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    figures = args.result_root / "figures"
    plot_reports(history, matrix, run["selected_epoch"], figures / f"learning_curves_seed{args.seed}.png",
                 figures / f"confusion_seed{args.seed}.png")
    run.setdefault("output_inventory", {}).update(inventory)
    run["clean_evaluation"] = {"device": str(device), "data_root": str(data_root), "baseline": str(baseline)}
    write_json(run_path, run)
    print(json.dumps(rows, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
