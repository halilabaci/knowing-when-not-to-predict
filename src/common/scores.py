"""Score floating-point logits of shape (N, K).

Each function returns an (N,) tensor on the input device. Larger values
indicate stronger OOD evidence. MSP and Energy promote extreme inputs to
float64 when needed. Energy raises OverflowError for an out-of-range result.
"""

import math
from numbers import Real
from sys import float_info

import torch


def _validate_logits(logits: torch.Tensor) -> None:
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a PyTorch tensor.")
    if logits.ndim != 2 or logits.numel() == 0:
        raise ValueError("logits must be non-empty with shape (N, K).")
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values.")


def _scaled_logits(
    logits: torch.Tensor, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_logits(logits)
    if not isinstance(temperature, Real) or not 0 < temperature <= float_info.max:
        raise ValueError("temperature must be a finite positive scalar.")

    temperature = float(temperature)
    limits = torch.finfo(logits.dtype)
    # Leave headroom for both the centered logits and the Energy correction.
    if logits.dtype != torch.float64 and (
        temperature < limits.tiny
        or temperature > limits.max / (2 * max(1, math.log(logits.shape[1])))
        or logits.detach().abs().amax() > limits.max / 2
    ):
        logits = logits.double()

    scale = temperature
    if temperature < float_info.min:
        # A device scalar avoids reciprocal overflow on CUDA for subnormal T.
        scale = logits.new_tensor(temperature)

    row_max = logits.amax(dim=1, keepdim=True)
    if logits.dtype == torch.float64 and temperature >= 1.0:
        # The half-range subtraction fits even for opposite float64 extremes.
        return (logits * 0.5 - row_max * 0.5) / (temperature * 0.5), row_max.squeeze(1)
    # At small T, a negative overflow in the scaled tail contributes zero mass.
    return (logits - row_max) / scale, row_max.squeeze(1)


def msp(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return one minus the largest temperature-scaled softmax probability."""
    scaled, _ = _scaled_logits(logits, temperature)
    return 1 - scaled.softmax(dim=1).amax(dim=1)


def maxlogit(logits: torch.Tensor) -> torch.Tensor:
    """Return the negative largest raw logit in each row."""
    _validate_logits(logits)
    return -logits.amax(dim=1)


def energy(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return temperature-scaled negative logsumexp in each row."""
    scaled, row_max = _scaled_logits(logits, temperature)
    temperature = float(temperature)
    lse = torch.logsumexp(scaled, dim=1)
    score = -row_max - temperature * lse
    finite = torch.isfinite(score)
    if not finite.all():
        # A large correction can overflow before it cancels a negative maximum.
        half_score = -row_max * 0.5 - (temperature * 0.5) * lse
        score = torch.where(finite, score, half_score * 2)
        if not torch.isfinite(score).all():
            raise OverflowError("Energy score is outside the finite floating-point range.")
    return score
