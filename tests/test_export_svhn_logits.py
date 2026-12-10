import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from scripts import export_svhn_logits as export
from src.common.utils import load_logits
from src.ood import datasets


_COUNT = 26_032
_CHECKPOINT = Path("seed42.pth")
_CHECKPOINT_BYTES = b"synthetic checkpoint"
_RUN = Path("outputs/run.json")
_OUTPUT = Path("outputs/svhn_logits.npz")


class SyntheticSVHN:
    def __init__(self, root, *, split, transform, download):
        self.labels = np.arange(_COUNT, dtype=np.int64) % 10

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return torch.tensor([index], dtype=torch.float32), int(self.labels[index])


class RecordingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.offsets = nn.Parameter(torch.arange(10, dtype=torch.float32))
        self.batch_sizes = []

    def forward(self, images):
        assert not self.training
        assert torch.is_inference_mode_enabled()
        self.batch_sizes.append(len(images))
        return images + self.offsets


@pytest.fixture
def args(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _CHECKPOINT.write_bytes(_CHECKPOINT_BYTES)
    _RUN.parent.mkdir()
    _RUN.write_text(json.dumps({"checkpoint_sha256": hashlib.sha256(_CHECKPOINT_BYTES).hexdigest()}), encoding="utf-8")
    return ["--checkpoint", str(_CHECKPOINT), "--data-root", "svhn", "--output", str(_OUTPUT), "--device", "cpu"]


@pytest.fixture
def synthetic_model(monkeypatch):
    model = RecordingModel()

    def load_checkpoint(file, device):
        assert file.read() == _CHECKPOINT_BYTES
        assert device == torch.device("cpu")
        return model

    monkeypatch.setattr(export, "load_model", Mock(side_effect=load_checkpoint))
    monkeypatch.setattr(datasets, "SVHN", Mock(side_effect=SyntheticSVHN))
    return model


@pytest.fixture
def predictions(monkeypatch):
    ids = np.arange(_COUNT, dtype=np.int64)
    outputs = {
        "logits": ids[:, None].astype(np.float32) + np.arange(10, dtype=np.float32),
        "labels": ids % 10,
        "sample_ids": ids,
    }
    monkeypatch.setattr(export, "predict_logits", lambda *_: tuple(outputs.values()))
    return outputs


@pytest.mark.parametrize("missing", [True, False], ids=["missing-checkpoint", "hash-mismatch"])
def test_rejects_unverified_checkpoint_before_loading(args, monkeypatch, capsys, missing):
    model_loader = Mock()
    monkeypatch.setattr(export, "load_model", model_loader)
    if missing:
        _CHECKPOINT.unlink()
        expected_error = _CHECKPOINT.name
    else:
        _CHECKPOINT.write_bytes(b"changed checkpoint")
        expected_error = "Checkpoint SHA-256 does not match"

    with pytest.raises(SystemExit) as error:
        export.main(args)

    assert error.value.code == 1
    assert expected_error in capsys.readouterr().err
    model_loader.assert_not_called()
    assert not _OUTPUT.exists()


@pytest.mark.parametrize("options", [[], ["--batch-size", "256", "--overwrite"]], ids=["default", "overwrite"])
def test_exports_all_samples_including_last_batch(args, synthetic_model, options):
    if options:
        _OUTPUT.write_bytes(b"old output")
    weights = synthetic_model.offsets.detach().clone()
    before_run = _RUN.read_bytes()

    assert export.main(args + options) == 0

    batch_size = 256 if options else 128
    full_batches, last_batch = divmod(_COUNT, batch_size)
    assert synthetic_model.batch_sizes == [batch_size] * full_batches + [last_batch]
    torch.testing.assert_close(synthetic_model.offsets, weights, atol=0, rtol=0)
    assert _CHECKPOINT.read_bytes() == _CHECKPOINT_BYTES
    assert _RUN.read_bytes() == before_run
    assert datasets.SVHN.call_args.kwargs["split"] == "test"
    assert datasets.SVHN.call_args.kwargs["download"] is False
    assert datasets.SVHN.call_args.kwargs["root"] == Path("svhn")
    expected_ids = np.arange(_COUNT, dtype=np.int64)
    expected_logits = expected_ids[:, None].astype(np.float32) + np.arange(10, dtype=np.float32)
    expected = (expected_logits, expected_ids % 10, expected_ids)
    with np.load(_OUTPUT, allow_pickle=False) as saved:
        assert set(saved.files) == {"logits", "labels", "sample_ids"}
        for name, array in zip(("logits", "labels", "sample_ids"), expected, strict=True):
            assert saved[name].dtype == array.dtype
            np.testing.assert_array_equal(saved[name], array)
    for actual, array in zip(load_logits(_OUTPUT), expected, strict=True):
        np.testing.assert_array_equal(actual, array)


@pytest.mark.parametrize(
    ("field", "change", "message"),
    [
        ("logits", lambda values: values[:-1], "Expected float32 logits"),
        ("logits", lambda values: values.astype(np.float64), "Expected float32 logits"),
        ("logits", lambda values: np.full_like(values, np.inf), "logits must be finite"),
        ("sample_ids", lambda values: values[::-1], "sample IDs in test order"),
        ("sample_ids", lambda values: values + 1, "sample IDs in test order"),
        ("sample_ids", lambda values: values.astype(np.int32), "int64 sample IDs"),
        ("labels", lambda values: values.astype(np.int32), "Expected int64 labels"),
        ("labels", lambda values: (values + 1) % 10, "do not match the original SVHN test labels"),
    ],
)
def test_rejects_invalid_predictions(args, synthetic_model, predictions, monkeypatch, capsys, field, change, message):
    predictions[field] = change(predictions[field])
    save = Mock()
    monkeypatch.setattr(export, "save_logits", save)

    with pytest.raises(SystemExit) as error:
        export.main(args)

    assert error.value.code == 1
    assert message in capsys.readouterr().err
    save.assert_not_called()
    assert not _OUTPUT.exists()


def test_requires_explicit_overwrite(args, monkeypatch, capsys):
    _OUTPUT.write_bytes(b"old output")
    model_loader = Mock()
    monkeypatch.setattr(export, "load_model", model_loader)

    with pytest.raises(SystemExit) as error:
        export.main(args)

    assert error.value.code == 1
    assert "--overwrite" in capsys.readouterr().err
    assert _OUTPUT.read_bytes() == b"old output"
    model_loader.assert_not_called()


def test_round_trip_mismatch_preserves_existing_output(args, synthetic_model, predictions, monkeypatch, capsys):
    _OUTPUT.write_bytes(b"old output")

    def read_corrupted_logits(path):
        assert path != _OUTPUT
        logits, labels, ids = load_logits(path)
        logits[0, 0] += 1
        return logits, labels, ids

    monkeypatch.setattr(export, "load_logits", read_corrupted_logits)

    with pytest.raises(SystemExit) as error:
        export.main(args + ["--overwrite"])

    assert error.value.code == 1
    assert "round-trip mismatch for logits" in capsys.readouterr().err
    assert _OUTPUT.read_bytes() == b"old output"
    assert not list(_OUTPUT.parent.glob(".svhn-export-*"))
