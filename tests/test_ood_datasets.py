from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.common.datasets import get_eval_transform
from src.common.inference import predict_logits
from src.ood import datasets


class SyntheticSVHN:
    labels = (9, 0, 5, 2, 9)

    def __init__(self, root, *, split, transform, download):
        self.transform = transform

    @staticmethod
    def image(index):
        return Image.new("RGB", (32, 32), (index, 2 * index, 3 * index))

    def __getitem__(self, index):
        label = self.labels[index]
        return self.transform(self.image(index % len(self))), label

    def __len__(self):
        return len(self.labels)


@pytest.fixture
def svhn_constructor(monkeypatch):
    constructor = Mock(side_effect=SyntheticSVHN)
    monkeypatch.setattr(datasets, "SVHN", constructor)
    return constructor


def test_indexed_svhn_uses_test_split_and_preserves_sample(svhn_constructor):
    root = Path("unused-svhn-root")
    dataset = datasets.IndexedSVHN(root, download=True)

    image, label, sample_id = dataset[1]

    assert svhn_constructor.call_args.kwargs["root"] == root
    assert svhn_constructor.call_args.kwargs["split"] == "test"
    assert svhn_constructor.call_args.kwargs["download"] is True
    assert len(dataset) == len(SyntheticSVHN.labels)
    assert image.shape == (3, 32, 32)
    assert image.dtype == torch.float32
    torch.testing.assert_close(image, get_eval_transform()(SyntheticSVHN.image(1)))
    assert (label, sample_id) == (0, 1)
    assert dataset[-1][1:] == (9, 4)


def test_indexed_svhn_returns_float32_with_float64_default(svhn_constructor):
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        image, _, _ = datasets.IndexedSVHN("unused-svhn-root")[0]
        assert image.dtype == torch.float32
    finally:
        torch.set_default_dtype(original_dtype)


def test_svhn_loader_defaults_and_overrides(svhn_constructor):
    loader = datasets.build_svhn_loader("unused-svhn-root")
    assert loader.batch_size == 128
    assert loader.num_workers == 0
    assert loader.pin_memory is False
    assert svhn_constructor.call_args.kwargs["download"] is False

    loader = datasets.build_svhn_loader(
        "unused-svhn-root", batch_size=2, num_workers=2, download=True, pin_memory=True
    )
    assert loader.batch_size == 2
    assert loader.num_workers == 2
    assert loader.pin_memory is True
    assert svhn_constructor.call_args.kwargs["download"] is True


def test_svhn_loader_preserves_order_and_incomplete_batch(svhn_constructor):
    loader = datasets.build_svhn_loader("unused-svhn-root", batch_size=2)
    batches = list(loader)

    assert [images.shape for images, _, _ in batches] == [
        (2, 3, 32, 32), (2, 3, 32, 32), (1, 3, 32, 32)
    ]
    for images, labels, ids in batches:
        assert images.dtype == torch.float32
        assert labels.dtype == ids.dtype == torch.int64
    assert torch.cat([labels for _, labels, _ in batches]).tolist() == list(SyntheticSVHN.labels)
    assert torch.cat([ids for _, _, ids in batches]).tolist() == list(range(len(loader.dataset)))


def test_svhn_loader_works_with_predict_logits(svhn_constructor):
    loader = datasets.build_svhn_loader("unused-svhn-root", batch_size=2)
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10))

    logits, labels, ids = predict_logits(model, loader)

    assert logits.shape == (len(loader.dataset), 10)
    assert logits.dtype == np.float32
    assert np.isfinite(logits).all()
    assert labels.dtype == ids.dtype == np.int64
    np.testing.assert_array_equal(labels, SyntheticSVHN.labels)
    np.testing.assert_array_equal(ids, np.arange(len(loader.dataset)))
