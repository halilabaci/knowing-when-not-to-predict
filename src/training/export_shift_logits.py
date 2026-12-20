"""Export SVHN and CIFAR-10-C logits from a finalized CIFAR-10 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.dataset_setup import CIFAR_TEST_COUNT, SEVERITIES, SVHN_TEST_COUNT, verify_corruptions
from src.common.inference import load_model, predict_logits
from src.common.utils import load_logits, save_logits
from src.ood.datasets import build_svhn_loader
from src.robustness.corruptions import CORRUPTIONS, build_cifar10c_loader
from src.training.train import get_device, write_json


def export_condition(model, loader, device, expected_labels, destination, temporary):
    logits, labels, ids = predict_logits(model, loader, device)
    if not np.array_equal(ids, np.arange(len(expected_labels))) or not np.array_equal(labels, expected_labels):
        raise ValueError(f"{destination.name}: labels or IDs differ from the original test set.")
    staged = temporary / destination.name
    save_logits(staged, logits, labels, ids)
    with staged.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged.replace(destination)
    return digest


def export_run(args, run_path, checkpoint):
    run = json.loads(run_path.read_text(encoding="utf-8-sig"))
    if run["seed"] != args.seed:
        raise ValueError(f"{run_path} does not describe seed {args.seed}.")

    export_corruptions = args.dataset in ("all", "cifar10c")
    if export_corruptions:
        _, clean_labels, clean_ids = load_logits(run_path.parent / "test_logits.npz")
        if not np.array_equal(clean_ids, np.arange(CIFAR_TEST_COUNT)):
            raise ValueError("Clean logits must cover the complete CIFAR-10 test set in its original order.")
        corruption_root = args.data_root / "CIFAR-10-C"
        verify_corruptions(corruption_root, clean_labels)

    device = get_device(args.device)
    batch_size = args.batch_size or run["config"]["training"]["batch_size"]
    loader_options = {"batch_size": batch_size, "pin_memory": device.type == "cuda"}
    with checkpoint.open("rb") as file:
        checkpoint_sha = hashlib.file_digest(file, "sha256").hexdigest()
        if checkpoint_sha != run["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA-256 does not match the run manifest.")
        file.seek(0)
        model = load_model(file, device)

    inventory = run.setdefault("output_inventory", {})
    run_root = run_path.parent
    with TemporaryDirectory(prefix=".shift-export-", dir=run_root) as folder:
        temporary = Path(folder)

        def publish(key, dataset, loader, labels, destination, **condition):
            digest = export_condition(model, loader, device, labels, destination, temporary)
            inventory[key] = {
                "path": destination.as_posix(),
                "dataset": dataset,
                "split": "test",
                "count": len(labels),
                "checkpoint_sha256": checkpoint_sha,
                "npz_sha256": digest,
                **condition,
            }
            write_json(run_path, run)
            print(f"Seed {args.seed}: exported {len(labels):,} examples to {destination}", flush=True)

        if args.dataset in ("all", "svhn"):
            loader = build_svhn_loader(args.data_root, **loader_options)
            labels = loader.dataset.dataset.labels
            if len(labels) != SVHN_TEST_COUNT:
                raise ValueError(f"SVHN test split must contain {SVHN_TEST_COUNT:,} examples.")
            publish("svhn", "svhn", loader, labels, run_root / "svhn_logits.npz")

        if export_corruptions:
            for corruption in CORRUPTIONS:
                for severity in range(1, SEVERITIES + 1):
                    key = f"{corruption}_s{severity}"
                    loader = build_cifar10c_loader(corruption_root, corruption, severity, **loader_options)
                    publish(
                        key, "cifar10c", loader, clean_labels, run_root / "corruptions" / f"{key}.npz",
                        corruption=corruption, severity=severity,
                    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    parser.add_argument("--dataset", choices=("all", "svhn", "cifar10c"), default="all")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args(argv)
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive.")

    # Match training, clean evaluation and calibration for the primary seed.
    run_root = args.output_root if args.seed == 42 else args.output_root / f"seed{args.seed}"
    run_path = run_root / "run.json"
    try:
        run = json.loads(run_path.read_text(encoding="utf-8-sig"))
        checkpoint = Path(run["checkpoint"].replace("\\", "/"))
        lock = checkpoint.parent / f".seed{args.seed}.lock"
        with lock.open("x", encoding="utf-8"):
            pass
        try:
            export_run(args, run_path, checkpoint)
        finally:
            lock.unlink()
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Shift export failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
