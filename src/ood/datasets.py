"""SVHN test data for OOD evaluation."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import SVHN

from src.common.datasets import get_eval_transform


class IndexedSVHN(Dataset):
    """Return each test image with its digit label and original index."""

    def __init__(self, root: str | Path, *, download: bool = False) -> None:
        self.dataset = SVHN(
            root=root, split="test", transform=get_eval_transform(), download=download
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, label = self.dataset[index]
        if index < 0:
            index += len(self)
        return image.to(dtype=torch.float32), label, index


def build_svhn_loader(
    root: str | Path,
    *,
    batch_size: int = 128,
    num_workers: int = 0,
    download: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    """Load the official test split in original order, including the final batch."""
    return DataLoader(
        IndexedSVHN(root, download=download),
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        drop_last=False,
    )
