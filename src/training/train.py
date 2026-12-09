"""Train the V2 CIFAR-10 baseline and publish its validation-selected checkpoint."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch import nn
import torchvision
from tqdm import tqdm
import yaml

from src.common.datasets import build_cifar10_loaders
from src.models.resnet import build_model


def atomic_write(path, writer):
    """Keep an existing artifact intact if writing a replacement fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_split(split_root, split):
    split_root.mkdir(parents=True, exist_ok=True)
    lock = split_root / ".split.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        for name, indices in (("train_indices", split["train_ids"]), ("val_indices", split["val_ids"])):
            path = split_root / f"{name}.npy"
            if path.exists():
                if not np.array_equal(np.load(path, allow_pickle=False), indices):
                    raise ValueError(f"Existing split differs: {path}. Use a separate --split-root.")
                continue

            def write(temporary):
                with temporary.open("wb") as file:
                    np.save(file, indices, allow_pickle=False)

            atomic_write(path, write)
    finally:
        lock.unlink()


def run_epoch(model, loader, criterion, device, scaler, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_total = torch.zeros((), device=device)
    correct = torch.zeros((), dtype=torch.int64, device=device)
    count = 0
    with torch.set_grad_enabled(training):
        for images, labels, _ in tqdm(loader, desc="Train" if training else "Validation", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=training and scaler.is_enabled()):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            count += labels.numel()
            loss_total += loss.detach().float() * labels.numel()
            correct += (logits.detach().argmax(dim=1) == labels).sum()
    return loss_total.item() / count, correct.item() / count


def write_json(path, data):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8"))


def write_history(path, history):
    def write(temporary):
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=history[0])
            writer.writeheader()
            writer.writerows(history)

    atomic_write(path, write)


def git_provenance():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
        return {"git_commit": commit, "git_dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def get_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use a CPU or CUDA device.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment.")
    return device


def train(args):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = config["seed"] if args.seed is None else args.seed
    if seed not in config["seeds"]:
        raise ValueError(f"Seed must be one of {config['seeds']}.")
    if args.data_root is not None:
        config["data"]["root"] = str(args.data_root)
    training = config["training"]
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.batch_size is not None:
        training["batch_size"] = args.batch_size
    if min(training["epochs"], training["batch_size"]) < 1 or args.num_workers < 0:
        raise ValueError("Epochs and batch size must be positive; workers cannot be negative.")
    if (training["optimizer"], training["scheduler"], training["loss"]) != (
        "sgd", "cosine_annealing", "cross_entropy",
    ):
        raise ValueError("V2 requires SGD, cosine annealing and cross-entropy.")
    config["seed"] = seed
    device = get_device(args.device)
    if args.no_amp:
        training["mixed_precision"] = False
    amp = training["mixed_precision"] and device.type == "cuda"
    run_root = args.output_root if seed == config["seeds"][0] else args.output_root / f"seed{seed}"
    state_path = args.checkpoint_root / f".training_seed{seed}" / "latest.pth"
    checkpoint = args.checkpoint_root / f"resnet18_seed{seed}.pth"
    metadata = {
        "config": config,
        "seed": seed,
        **git_provenance(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "mixed_precision": amp,
        "mkl_threading_layer": os.environ.get("MKL_THREADING_LAYER"),
        "num_workers": args.num_workers,
        "versions": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                     "torchvision": str(torchvision.__version__), "numpy": np.__version__},
    }

    lock_root = args.checkpoint_root if not args.benchmark else args.output_root / "benchmarks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock = lock_root / f".seed{seed}.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        run(args, seed, device, metadata, run_root, state_path, checkpoint)
    finally:
        lock.unlink()


def run(args, seed, device, metadata, run_root, state_path, checkpoint):
    config = metadata["config"]
    training = config["training"]
    data = config["data"]
    if not args.benchmark and not args.resume and any(
        path.exists() for path in (state_path, checkpoint, run_root / "run.json")
    ):
        raise FileExistsError("Run artifacts already exist. Use --resume or separate output/checkpoint roots.")
    previous = None
    if args.resume:
        previous = torch.load(state_path, map_location="cpu", weights_only=True)
        if previous["metadata"] != metadata:
            raise ValueError("Resume requires the original effective configuration, environment and Git commit.")
        published = run_root / "run.json"
        if len(previous["history"]) == training["epochs"] and published.is_file() and checkpoint.is_file():
            recorded = json.loads(published.read_text(encoding="utf-8"))
            with checkpoint.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() == recorded["checkpoint_sha256"]:
                    print(f"Run already complete; checkpoint: {checkpoint}")
                    return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    loaders, split = build_cifar10_loaders(
        data["root"], seed=seed, split_seed=data["split_seed"], train_size=data["train_size"],
        val_size=data["val_size"], batch_size=training["batch_size"],
        num_workers=args.num_workers, pin_memory=device.type == "cuda", include_test=False,
    )
    save_split(args.split_root, split)
    model = build_model(num_classes=config["model"]["num_classes"]).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=training["learning_rate"], momentum=training["momentum"],
        weight_decay=training["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=metadata["mixed_precision"])
    criterion = nn.CrossEntropyLoss()
    history = []
    best_epoch, best_accuracy, best_weights = None, -1.0, None
    if previous is not None:
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])
        history = previous["history"]
        best_epoch = previous["best_epoch"]
        best_accuracy = previous["best_accuracy"]
        best_weights = previous["best_weights"]
        random.setstate(previous["python_rng"])
        torch.set_rng_state(previous["torch_rng"])
        loaders["train"].generator.set_state(previous["loader_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(previous["cuda_rng"], device)

    last_epoch = 1 if args.benchmark else training["epochs"]
    for epoch in range(len(history) + 1, last_epoch + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = run_epoch(model, loaders["train"], criterion, device, scaler, optimizer)
        val_loss, val_accuracy = run_epoch(model, loaders["val"], criterion, device, scaler)
        epoch_result = {
            "epoch": epoch, "learning_rate": lr,
            "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val_loss, "val_accuracy": val_accuracy,
            "seconds": perf_counter() - start,
            "peak_cuda_allocated_mib": (
                torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else None
            ),
        }
        history.append(epoch_result)
        print(json.dumps(epoch_result), flush=True)
        if args.benchmark:
            path = args.output_root / "benchmarks" / f"seed{seed}.json"
            write_json(path, {**metadata, "epoch_result": epoch_result})
            return

        scheduler.step()
        if val_accuracy > best_accuracy:
            best_epoch, best_accuracy = epoch, val_accuracy
            best_weights = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
        state = {
            "metadata": metadata, "history": history, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "best_weights": best_weights,
            "best_epoch": best_epoch, "best_accuracy": best_accuracy,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "loader_rng": loaders["train"].generator.get_state(),
            "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        }
        atomic_write(state_path, lambda tmp: torch.save(state, tmp))
        write_history(run_root / "history.csv", history)

    atomic_write(checkpoint, lambda tmp: torch.save({"model_state_dict": best_weights}, tmp))
    with checkpoint.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    write_history(run_root / "history.csv", history)
    write_json(run_root / "run.json", {
        **metadata, "selected_epoch": best_epoch, "validation_accuracy": best_accuracy,
        "checkpoint_sha256": checkpoint_hash, "checkpoint": str(checkpoint),
        "date": datetime.now(timezone.utc).isoformat(),
        "split": {"train": str(args.split_root / "train_indices.npy"),
                  "val": str(args.split_root / "val_indices.npy")},
    })
    print(f"Best epoch {best_epoch}; validation accuracy {best_accuracy:.4f}; checkpoint: {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/resnet18.yaml"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--split-root", type=Path, default=Path("splits"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Time one train/validation epoch without publishing weights.")
    mode.add_argument("--resume", action="store_true", help="Resume this seed from its last saved epoch.")
    args = parser.parse_args()
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
