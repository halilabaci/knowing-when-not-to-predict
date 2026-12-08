"""Shared input transforms and CIFAR-10 loading with original sample IDs."""
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

CLASS_NAMES = ("airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck")
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def get_eval_transform():
    """For 32x32 RGB PIL images or uint8 NumPy HWC arrays."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

def get_train_transform():
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


class _IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        return image, label, index


def build_cifar10_loaders(
    root,
    *,
    seed,
    split_seed,
    train_size=45_000,
    val_size=5_000,
    batch_size=128,
    num_workers=0,
    pin_memory=False,
    download=False,
    include_test=True,
):
    """Return loaders and original train/validation indices for run metadata."""
    train_data = datasets.CIFAR10(
        root, train=True, transform=get_train_transform(), download=download,
    )
    if min(train_size, val_size) < 1 or train_size + val_size != len(train_data):
        raise ValueError("Train and validation sizes must partition the CIFAR-10 training set.")

    split_generator = torch.Generator().manual_seed(split_seed)
    permutation = torch.randperm(len(train_data), generator=split_generator)
    train_ids = permutation[:train_size]
    val_ids = permutation[train_size:]

    val_data = datasets.CIFAR10(root, train=True, transform=get_eval_transform())
    train_subset = Subset(_IndexedDataset(train_data), train_ids.tolist())
    val_subset = Subset(_IndexedDataset(val_data), val_ids.tolist())
    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    train_generator = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(
            train_subset, shuffle=True, generator=train_generator, **loader_options,
        ),
        "val": DataLoader(val_subset, **loader_options),
    }
    if include_test:
        test_data = datasets.CIFAR10(
            root, train=False, transform=get_eval_transform(), download=download,
        )
        loaders["test"] = DataLoader(_IndexedDataset(test_data), **loader_options)
    return loaders, {"train_ids": train_ids.numpy(), "val_ids": val_ids.numpy()}
