"""Targeted V2 score-direction and shared scoring contract tests."""
import numpy as np
import pytest
from scipy.special import logsumexp, softmax

from src.common.scores import energy, maxlogit, msp


def test_all_scores_high_means_ood_for_separable_example():
    z = np.zeros((2, 10), dtype=np.float32)
    z[0, 0] = 10.0  # confident ID example
    for scores in (msp(z), maxlogit(z), energy(z)):
        assert scores.shape == (2,)
        assert scores[1] > scores[0]
    assert (1 - msp(z))[0] > (1 - msp(z))[1]
    assert (-maxlogit(z))[0] > (-maxlogit(z))[1]
    assert (-energy(z))[0] > (-energy(z))[1]


def test_formula_and_temperature():
    z = np.arange(20, dtype=np.float64).reshape(2, 10) - 10
    for T in (1.0, 2.5):
        np.testing.assert_allclose(msp(z, T), 1 - softmax(z / T, axis=1).max(axis=1))
        np.testing.assert_allclose(energy(z, T), -T * logsumexp(z / T, axis=1))
    np.testing.assert_allclose(maxlogit(z), -z.max(axis=1))
    np.testing.assert_array_equal(np.argsort(maxlogit(z)), np.argsort(maxlogit(z / 2.5)))


def test_extreme_but_finite_logits():
    z = np.full((2, 10), -1000.0)
    z[0, 1] = 1000.0
    assert np.isfinite(msp(z)).all()
    assert np.isfinite(energy(z)).all()
    assert msp(z)[0] == pytest.approx(0)
    assert msp(z)[1] == pytest.approx(0.9)


@pytest.mark.parametrize("bad_T", [0, -1, float("nan"), float("inf"), [1]])
def test_invalid_temperature(bad_T):
    z = np.zeros((2, 10))
    for fn in (msp, energy):
        with pytest.raises(ValueError, match="positive scalar"):
            fn(z, bad_T)


@pytest.mark.parametrize("bad_logits", [np.zeros((0, 10)), np.zeros((2, 9)), np.full((1, 10), np.nan)])
def test_invalid_logits(bad_logits):
    for fn in (msp, maxlogit, energy):
        with pytest.raises(ValueError):
            fn(bad_logits)
