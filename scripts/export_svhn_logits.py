"""Export and verify Seed 42 logits for the complete SVHN test split."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from src.common.inference import load_model, predict_logits
from src.common.utils import load_logits, save_logits
from src.ood.datasets import build_svhn_loader


_RUN_PATH = Path("outputs/run.json")
_TEST_COUNT = 26_032


def _validate_svhn_outputs(logits, labels, sample_ids, expected_labels):
    if logits.shape != (_TEST_COUNT, 10) or logits.dtype != np.float32:
        raise ValueError(f"Expected float32 logits with shape ({_TEST_COUNT}, 10).")
    if not np.isfinite(logits).all():
        raise ValueError("SVHN logits must be finite.")
    if labels.shape != (_TEST_COUNT,) or labels.dtype != np.int64:
        raise ValueError(f"Expected int64 labels with shape ({_TEST_COUNT},).")
    expected_ids = np.arange(_TEST_COUNT, dtype=np.int64)
    if sample_ids.dtype != np.int64 or not np.array_equal(sample_ids, expected_ids):
        raise ValueError(f"Expected int64 sample IDs in test order, 0..{_TEST_COUNT - 1}.")
    if not np.array_equal(labels, expected_labels):
        raise ValueError("Export labels do not match the original SVHN test labels.")


def export_svhn_logits(
    checkpoint: Path,
    data_root: Path,
    output: Path,
    *,
    device: torch.device,
    batch_size: int,
    overwrite: bool,
) -> None:
    if output.suffix != ".npz":
        raise ValueError("Expected an .npz output path.")
    if not overwrite and (output.exists() or output.is_symlink()):
        raise FileExistsError(f"Output already exists: {output}. Use --overwrite to replace it.")

    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
        run = json.loads(_RUN_PATH.read_text(encoding="utf-8-sig"))
        if not isinstance(run, dict) or digest != run.get("checkpoint_sha256"):
            raise ValueError(f"Checkpoint SHA-256 does not match {_RUN_PATH}.")
        file.seek(0)
        model = load_model(file, device)

    loader = build_svhn_loader(
        data_root, batch_size=batch_size, download=False, pin_memory=device.type == "cuda"
    )
    if len(loader.dataset) != _TEST_COUNT:
        raise ValueError(f"Expected {_TEST_COUNT} SVHN test samples, got {len(loader.dataset)}.")
    outputs = predict_logits(model, loader, device)
    _validate_svhn_outputs(*outputs, expected_labels=loader.dataset.dataset.labels)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".svhn-export-", dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        save_logits(staged, *outputs)
        saved = load_logits(staged)
        for name, original, restored in zip(("logits", "labels", "sample_ids"), outputs, saved, strict=True):
            if original.dtype != restored.dtype or not np.array_equal(original, restored):
                raise ValueError(f"SVHN NPZ round-trip mismatch for {name}.")
        if overwrite:
            staged.replace(output)
        else:
            # Link only if the destination is still absent after inference.
            output.hardlink_to(staged)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/svhn_logits.npz"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output after verification.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    try:
        export_svhn_logits(
            args.checkpoint,
            args.data_root,
            args.output,
            device=torch.device(args.device),
            batch_size=args.batch_size,
            overwrite=args.overwrite,
        )
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"SVHN export failed: {error}\n")
    print(f"Exported {_TEST_COUNT:,} verified SVHN test samples to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
