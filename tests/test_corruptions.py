import pickle

import numpy as np
import pytest
import torch
from torch import nn

from src.common.datasets import get_eval_transform
from src.common.inference import predict_logits
from src.robustness import corruptions


_LABELS = (7, 0, 4)


@pytest.fixture
def cifar10c_images(tmp_path, monkeypatch):
    monkeypatch.setattr(corruptions, "_SAMPLES_PER_SEVERITY", len(_LABELS))
    shape = (5 * len(_LABELS), 32, 32, 3)
    for corruption_index, name in enumerate(corruptions.CORRUPTIONS):
        values = corruption_index * shape[0] + np.arange(shape[0], dtype=np.uint8)
        images = np.broadcast_to(values[:, None, None, None], shape)
        np.save(tmp_path / f"{name}.npy", images)
    return tmp_path


@pytest.fixture(params=[pytest.param(1, id="shared"), pytest.param(5, id="repeated")])
def label_repetitions(request):
    return request.param


@pytest.fixture
def cifar10c_files(cifar10c_images, label_repetitions):
    labels = np.tile(np.array(_LABELS, dtype=np.uint8), label_repetitions)
    np.save(cifar10c_images / "labels.npy", labels)
    return cifar10c_images


@pytest.mark.parametrize("severity", range(1, 6))
@pytest.mark.parametrize("corruption", corruptions.CORRUPTIONS)
def test_reads_samples_from_correct_block(cifar10c_files, corruption, severity):
    dataset = corruptions.CIFAR10C(cifar10c_files, corruption, severity)
    assert len(dataset) == len(_LABELS)

    transform = get_eval_transform()
    file_value_start = corruptions.CORRUPTIONS.index(corruption) * 5 * len(_LABELS)
    for index in range(len(dataset)):
        image, label, sample_id = dataset[index]
        pixel = file_value_start + (severity - 1) * len(_LABELS) + index
        raw_image = np.full((32, 32, 3), pixel, dtype=np.uint8)
        assert image.shape == (3, 32, 32)
        assert image.dtype == torch.float32
        torch.testing.assert_close(image, transform(raw_image))
        assert (label, sample_id) == (_LABELS[index], index)


def test_accepts_full_size_labels_and_preserves_test_ids(tmp_path, monkeypatch, label_repetitions):
    # Keep the real sample counts while reducing the synthetic image file size.
    monkeypatch.setattr(corruptions, "_IMAGE_SHAPE", (1, 1, 3))
    labels = np.arange(10_000, dtype=np.int64) % 10
    np.save(tmp_path / "labels.npy", np.tile(labels, label_repetitions))
    np.save(tmp_path / "fog.npy", np.zeros((50_000, 1, 1, 3), dtype=np.uint8))

    for severity in range(1, 6):
        dataset = corruptions.CIFAR10C(tmp_path, "fog", severity)
        assert len(dataset) == 10_000
        for index in (0, 4321, 9999):
            assert dataset[index][1:] == (labels[index], index)


def test_indices_stay_within_selected_severity(cifar10c_files):
    dataset = corruptions.CIFAR10C(cifar10c_files, "fog", 3)
    assert dataset[-1][1:] == (_LABELS[-1], len(dataset) - 1)
    for index in (-len(dataset) - 1, len(dataset)):
        with pytest.raises(IndexError, match="out of range"):
            dataset[index]


@pytest.mark.parametrize("severity", [0, 6, 1.0, "2", True])
def test_rejects_invalid_severity(tmp_path, severity):
    with pytest.raises(ValueError, match="severity.*1 to 5"):
        corruptions.CIFAR10C(tmp_path, "fog", severity)


@pytest.mark.parametrize("corruption", ["snow", "../fog", None])
def test_rejects_invalid_corruption(tmp_path, corruption):
    with pytest.raises(ValueError, match="Unsupported corruption"):
        corruptions.CIFAR10C(tmp_path, corruption, 1)


def test_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="fog.npy"):
        corruptions.CIFAR10C(tmp_path, "fog", 1)


@pytest.mark.parametrize(
    ("shape", "dtype", "message"),
    [((14, 32, 32, 3), np.uint8, "shape"),
     ((15, 3, 32, 32), np.uint8, "shape"),
     ((15, 32, 32, 3), np.float32, "dtype uint8")],
)
def test_rejects_invalid_image_array(cifar10c_images, shape, dtype, message):
    np.save(cifar10c_images / "fog.npy", np.zeros(shape, dtype=dtype))
    with pytest.raises(ValueError, match=message):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


@pytest.mark.parametrize("shape", [(0,), (2,), (14,), (3, 1), (5, 3)])
def test_rejects_invalid_label_shape(cifar10c_images, shape):
    np.save(cifar10c_images / "labels.npy", np.zeros(shape, dtype=np.int64))
    with pytest.raises(ValueError, match=r"labels.npy must have shape \(3,\) or \(15,\)"):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


@pytest.mark.parametrize(
    ("dtype", "last_label"),
    [(np.float32, 0), (np.bool_, False), (np.uint8, 10), (np.int64, -1)],
)
def test_rejects_invalid_labels(cifar10c_images, label_repetitions, dtype, last_label):
    labels = np.zeros(len(_LABELS) * label_repetitions, dtype=dtype)
    labels[-1] = last_label
    np.save(cifar10c_images / "labels.npy", labels)
    with pytest.raises(ValueError, match=r"integer labels in 0\.\.9"):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


def test_rejects_inconsistent_repeated_blocks(cifar10c_images):
    labels = list(_LABELS) * 4 + [0, 7, 4]
    np.save(cifar10c_images / "labels.npy", labels)
    with pytest.raises(ValueError, match="blocks must match"):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


def test_rejects_truncated_file(cifar10c_images):
    path = cifar10c_images / "fog.npy"
    with path.open("r+b") as file:
        file.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match="Invalid NPY file.*fog.npy"):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


def test_rejects_trailing_bytes(cifar10c_images):
    with (cifar10c_images / "fog.npy").open("ab") as file:
        file.write(b"extra")
    with pytest.raises(ValueError, match="Invalid NPY file size.*fog.npy"):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


def test_rejects_npz_disguised_as_npy(cifar10c_images):
    with (cifar10c_images / "fog.npy").open("wb") as file:
        np.savez(file, images=np.zeros(1))
    with pytest.raises(ValueError, match="single NPY array.*fog.npy"):
        corruptions.CIFAR10C(cifar10c_images, "fog", 1)


def test_worker_serialization_reopens_readonly_memmap(cifar10c_files):
    dataset = corruptions.CIFAR10C(cifar10c_files, "fog", 2)
    serialized = pickle.dumps(dataset)
    assert len(serialized) < (cifar10c_files / "fog.npy").stat().st_size
    restored = pickle.loads(serialized)
    assert isinstance(restored._images, np.memmap)
    assert restored._images.mode == "r"
    torch.testing.assert_close(restored[-1], dataset[-1])


def test_loader_keeps_order_and_incomplete_batch(cifar10c_files):
    default_loader = corruptions.build_cifar10c_loader(cifar10c_files, "motion_blur", 4)
    assert (default_loader.batch_size, default_loader.num_workers) == (128, 0)

    loader = corruptions.build_cifar10c_loader(cifar10c_files, "motion_blur", 4, batch_size=2)
    batches = list(loader)
    assert [images.shape for images, _, _ in batches] == [(2, 3, 32, 32), (1, 3, 32, 32)]
    assert torch.cat([labels for _, labels, _ in batches]).tolist() == list(_LABELS)
    assert torch.cat([ids for _, _, ids in batches]).tolist() == list(range(len(_LABELS)))
    assert all(labels.dtype == ids.dtype == torch.int64 for _, labels, ids in batches)


def test_loader_works_with_predict_logits(cifar10c_files):
    loader = corruptions.build_cifar10c_loader(cifar10c_files, "gaussian_noise", 5, batch_size=2)
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10))

    logits, labels, ids = predict_logits(model, loader)

    assert logits.shape == (len(_LABELS), 10)
    assert logits.dtype == np.float32
    assert labels.dtype == ids.dtype == np.int64
    np.testing.assert_array_equal(labels, _LABELS)
    np.testing.assert_array_equal(ids, np.arange(len(_LABELS)))
