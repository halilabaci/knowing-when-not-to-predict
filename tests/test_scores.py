import math
from sys import float_info

import numpy as np
import pytest
import torch

from src.common.scores import energy, maxlogit, msp


def test_scores_match_known_values():
    logits = torch.tensor([[0, 0], [2 * math.log(3), 0]], dtype=torch.float64)

    torch.testing.assert_close(msp(logits), logits.new_tensor([0.5, 0.1]))
    torch.testing.assert_close(msp(logits, 2.0), logits.new_tensor([0.5, 0.25]))
    torch.testing.assert_close(maxlogit(logits), logits.new_tensor([0, -2 * math.log(3)]))
    torch.testing.assert_close(energy(logits), logits.new_tensor([-math.log(2), -math.log(10)]))
    torch.testing.assert_close(
        energy(logits, 2.0), logits.new_tensor([-2 * math.log(2), -2 * math.log(4)])
    )


@pytest.mark.parametrize("score", [msp, maxlogit, energy])
def test_higher_score_indicates_ood(score):
    confident, uniform = score(torch.tensor([[8.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    assert uniform > confident


@pytest.mark.parametrize("score", [msp, maxlogit, energy])
@pytest.mark.parametrize("classes", [1, 5, 10])
def test_score_shape_finiteness_and_input_preservation(score, classes):
    logits = torch.arange(4 * classes, dtype=torch.float32).reshape(4, classes)[::2]
    original = logits.clone()

    result = score(logits)

    assert result.shape == (2,)
    assert torch.isfinite(result).all()
    torch.testing.assert_close(logits, original, rtol=0, atol=0)


def test_scores_under_rowwise_constant_shifts():
    logits = torch.tensor([[1.0, 2.0, 0.0], [-3.0, 4.0, 1.0]], dtype=torch.float64)
    shifts = logits.new_tensor([7.0, -3.0])
    shifted = logits + shifts[:, None]

    torch.testing.assert_close(msp(shifted, 2.0), msp(logits, 2.0))
    torch.testing.assert_close(maxlogit(shifted), maxlogit(logits) - shifts)
    torch.testing.assert_close(energy(shifted, 2.0), energy(logits, 2.0) - shifts)


@pytest.mark.parametrize("score", [msp, energy])
@pytest.mark.parametrize("temperature", [0.0, -1.0, math.nan, math.inf, -math.inf, "1", None])
def test_rejects_invalid_temperature(score, temperature):
    with pytest.raises(ValueError, match="temperature.*finite positive"):
        score(torch.ones(1, 2), temperature)


@pytest.mark.parametrize("score", [msp, maxlogit, energy])
@pytest.mark.parametrize("shape", [(3,), (1, 2, 3), (0, 2), (2, 0)])
def test_rejects_invalid_shape_or_empty_logits(score, shape):
    with pytest.raises(ValueError, match=r"logits.*non-empty.*shape \(N, K\)"):
        score(torch.zeros(shape))


@pytest.mark.parametrize("score", [msp, maxlogit, energy])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_rejects_nonfinite_logits(score, value):
    with pytest.raises(ValueError, match="logits.*finite"):
        score(torch.tensor([[value, 1.0]]))


@pytest.mark.parametrize("score", [msp, maxlogit, energy])
@pytest.mark.parametrize(
    ("logits", "message"),
    [([[1.0, 2.0]], "PyTorch tensor"), (torch.tensor([[1, 2]]), "floating-point")],
)
def test_rejects_invalid_logit_types(score, logits, message):
    with pytest.raises(TypeError, match=message):
        score(logits)


def test_scores_are_stable_for_large_logits():
    logits = torch.tensor([[1e30, 1e30, -1e30], [-1e30, -1e30, -1e30]])

    torch.testing.assert_close(msp(logits, 1e-20), logits.new_tensor([0.5, 2 / 3]))
    torch.testing.assert_close(maxlogit(logits), logits.new_tensor([-1e30, 1e30]))
    torch.testing.assert_close(energy(logits, 1e-20), logits.new_tensor([-1e30, 1e30]))


def test_scores_support_temperature_outside_logit_dtype_range():
    logits = torch.tensor([[1.0, 1.0, 0.0]])

    torch.testing.assert_close(msp(logits, 1e-50), torch.tensor([0.5], dtype=torch.float64))
    torch.testing.assert_close(energy(logits, 1e-50), torch.tensor([-1.0], dtype=torch.float64))
    torch.testing.assert_close(
        energy(logits, 1e40), torch.tensor([-1e40 * math.log(3)], dtype=torch.float64)
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ),
    ],
)
@pytest.mark.parametrize(
    ("dtype", "magnitude", "temperature", "classes"),
    [(torch.float32, 3e38, 1.2e38, 10), (torch.float64, 1.5e308, 1e308, 2)],
)
def test_scores_match_float64_reference_when_centering_would_overflow(
    device, dtype, magnitude, temperature, classes
):
    logits = torch.tensor([[magnitude] + [-magnitude] * (classes - 1)], dtype=dtype, device=device)
    reference = logits.cpu().double() / temperature

    torch.testing.assert_close(
        msp(logits, temperature).cpu(), 1 - reference.softmax(dim=1).amax(dim=1)
    )
    torch.testing.assert_close(
        energy(logits, temperature).cpu(), -temperature * torch.logsumexp(reference, dim=1)
    )


def test_energy_handles_cancellation_after_a_large_correction():
    logits = torch.full((1, 10), -1.7e308, dtype=torch.float64)
    expected = logits.new_tensor([(1.7 - math.log(10)) * 1e308])

    torch.testing.assert_close(energy(logits, 1e308), expected)


def test_energy_raises_for_a_result_outside_float64_range():
    with pytest.raises(OverflowError, match="Energy score.*finite"):
        energy(torch.zeros(1, 10, dtype=torch.float64), float_info.max)


def test_scores_keep_normal_float32_dtype_and_values():
    logits = torch.tensor([[2.5, -1.0, 0.0], [-8.5, 4.5, 2.0]], dtype=torch.float32)
    temperature = 2.0
    row_max = logits.amax(dim=1, keepdim=True)
    centered = (logits - row_max) / temperature

    torch.testing.assert_close(
        msp(logits, temperature), 1 - centered.softmax(dim=1).amax(dim=1), rtol=0, atol=0
    )
    torch.testing.assert_close(maxlogit(logits), -row_max.squeeze(1), rtol=0, atol=0)
    torch.testing.assert_close(
        energy(logits, temperature),
        -row_max.squeeze(1) - temperature * torch.logsumexp(centered, dim=1),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("score", [msp, maxlogit, energy])
def test_numpy_scores_match_tensor_scores_without_changing_input(score):
    logits = np.arange(30, dtype=np.float32).reshape(3, 10)[:, ::-1]
    logits.setflags(write=False)
    expected = score(torch.from_numpy(logits.copy())).numpy()
    original = logits.copy()

    result = score(logits)

    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(logits, original)


@pytest.mark.parametrize("score", [msp, energy])
def test_temperature_keyword_matches_documented_alias(score):
    logits = np.array([[0.0, 1.0]], dtype=np.float32)
    np.testing.assert_array_equal(score(logits, T=2.0), score(logits, temperature=2.0))
    with pytest.raises(TypeError, match="only one"):
        score(logits, temperature=1.0, T=2.0)
    with pytest.raises(ValueError, match="temperature.*finite positive"):
        score(logits, T=None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("temperature", [2.0, 1e-320])
def test_cuda_matches_cpu(temperature):
    logits = torch.tensor([[2.5, -1.0, 0.0], [-8.5, 4.5, 2.0], [1.0, 1.0, 1.0]])
    gpu_logits = logits.cuda()

    torch.testing.assert_close(msp(gpu_logits, temperature).cpu(), msp(logits, temperature))
    torch.testing.assert_close(maxlogit(gpu_logits).cpu(), maxlogit(logits))
    torch.testing.assert_close(energy(gpu_logits, temperature).cpu(), energy(logits, temperature))
