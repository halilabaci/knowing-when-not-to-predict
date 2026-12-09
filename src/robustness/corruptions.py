"""Load CIFAR-10-C with the original CIFAR-10 test indices."""

from numbers import Integral
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.datasets import get_eval_transform


CORRUPTIONS = ("gaussian_noise", "motion_blur", "fog")
_SEVERITIES = 5
_SAMPLES_PER_SEVERITY = 10_000
_IMAGE_SHAPE = (32, 32, 3)


def _load_npy(path: Path) -> np.memmap:
    try:
        array = np.load(path, mmap_mode="r", allow_pickle=False)
    except FileNotFoundError:
        raise
    except (OSError, EOFError, ValueError) as error:
        raise ValueError(f"Invalid NPY file {path}: {error}") from error
    if not isinstance(array, np.memmap):
        array.close()
        raise ValueError(f"Expected a single NPY array in {path}.")
    if path.stat().st_size != array.offset + array.nbytes:
        raise ValueError(f"Invalid NPY file size for {path}.")
    return array


class CIFAR10C(Dataset):
    """One corruption and severity, in original CIFAR-10 test order."""

    def __init__(self, root: str | Path, corruption: str, severity: int) -> None:
        if not isinstance(corruption, str) or corruption not in CORRUPTIONS:
            raise ValueError(f"Unsupported corruption {corruption!r}. Expected one of {CORRUPTIONS}.")
        if (
            isinstance(severity, bool)
            or not isinstance(severity, Integral)
            or not 1 <= severity <= _SEVERITIES
        ):
            raise ValueError(f"severity must be an integer from 1 to {_SEVERITIES}.")

        root = Path(root)
        count = _SEVERITIES * _SAMPLES_PER_SEVERITY
        self._images_path = (root / f"{corruption}.npy").resolve()
        self._images = _load_npy(self._images_path)
        if self._images.shape != (count, *_IMAGE_SHAPE):
            raise ValueError(f"{self._images_path.name} must have shape {(count, *_IMAGE_SHAPE)}.")
        if self._images.dtype != np.uint8:
            raise ValueError(f"{self._images_path.name} must have dtype uint8.")

        labels = _load_npy(root / "labels.npy")
        if labels.shape not in ((_SAMPLES_PER_SEVERITY,), (count,)):
            raise ValueError(f"labels.npy must have shape ({_SAMPLES_PER_SEVERITY},) or ({count},).")
        if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() > 9:
            raise ValueError("labels.npy must contain integer labels in 0..9.")

        severity_index = int(severity) - 1
        if labels.shape == (count,):
            label_blocks = labels.reshape(_SEVERITIES, _SAMPLES_PER_SEVERITY)
            if not np.all(label_blocks == label_blocks[0]):
                raise ValueError("labels.npy blocks must match in original test order across severities.")
            labels = label_blocks[severity_index]

        self._start = severity_index * _SAMPLES_PER_SEVERITY
        self._labels = labels.copy()
        self._transform = get_eval_transform()

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"CIFAR-10-C sample index out of range: {index}.")
        # ToTensor receives a writable sample without copying the full memory map.
        image = self._transform(self._images[self._start + index].copy()).to(dtype=torch.float32)
        return image, int(self._labels[index]), index

    def __getstate__(self):
        # Spawned DataLoader workers reopen the file instead of copying its pixels.
        state = self.__dict__.copy()
        del state["_images"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._images = _load_npy(self._images_path)


def build_cifar10c_loader(
    root: str | Path,
    corruption: str,
    severity: int,
    *,
    batch_size: int = 128,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Return one severity in test index order, including the final batch."""
    return DataLoader(
        CIFAR10C(root, corruption, severity),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        drop_last=False,
    )
