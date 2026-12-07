import numpy as np
import pytest
from src.common.utils import save_logits, load_logits

def test_roundtrip(tmp_path):
    path = tmp_path / "test_logits.npz"
    z = np.zeros((4, 10), dtype=np.float32)
    y = np.arange(4)
    ids = np.arange(100, 104)
    save_logits(path, z, y, ids)
    for actual, expected in zip(load_logits(path), (z, y, ids)):
        np.testing.assert_array_equal(actual, expected)

def test_reject_bad_shape(tmp_path):
    with pytest.raises(ValueError):
        save_logits(tmp_path / "bad.npz", np.zeros((4, 9)), np.arange(4), np.arange(4))

def test_reject_duplicate_ids(tmp_path):
    with pytest.raises(ValueError):
        save_logits(tmp_path / "bad.npz", np.zeros((4, 10)), np.arange(4), np.zeros(4, dtype=int))
