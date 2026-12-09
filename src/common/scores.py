"""Score floating-point logits of shape (N, K).

Functions return (N,) scores as a NumPy array for NumPy input or as a tensor
on the input device for tensor input. Larger values indicate stronger OOD
evidence. MSP and Energy promote extreme inputs to float64 when needed.
Energy raises OverflowError for an out-of-range result.
"""

import math
from numbers import Real
from sys import float_info

import numpy as np
import torch


_UNSET_TEMPERATURE = object()


def _as_logits_tensor(logits: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(logits, np.ndarray):
        if not logits.flags.writeable or not logits.flags.c_contiguous:
            logits = logits.copy(order="C")
        logits = torch.from_numpy(logits)
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a PyTorch tensor or NumPy array.")
    if logits.ndim != 2 or logits.numel() == 0:
        raise ValueError("logits must be non-empty with shape (N, K).")
    if not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits must contain only finite values.")
    return logits


def _resolve_temperature(temperature, T) -> float:
    if temperature is _UNSET_TEMPERATURE:
        temperature = 1.0 if T is _UNSET_TEMPERATURE else T
    elif T is not _UNSET_TEMPERATURE:
        raise TypeError("Pass only one of temperature or T.")
    if not isinstance(temperature, Real) or not 0 < temperature <= float_info.max:
        raise ValueError("temperature must be a finite positive scalar.")
    return float(temperature)


def _match_input_type(scores: torch.Tensor, logits: np.ndarray | torch.Tensor):
    return scores.numpy() if isinstance(logits, np.ndarray) else scores


def _scaled_logits(
    logits: torch.Tensor, temperature: float
) -> tuple[torch.Tensor, torch.Tensor]:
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


def msp(
    logits: np.ndarray | torch.Tensor, temperature=_UNSET_TEMPERATURE, *, T=_UNSET_TEMPERATURE
) -> np.ndarray | torch.Tensor:
    """Return one minus max softmax using temperature (also T, default 1)."""
    logits_tensor = _as_logits_tensor(logits)
    scaled, _ = _scaled_logits(logits_tensor, _resolve_temperature(temperature, T))
    scores = 1 - scaled.softmax(dim=1).amax(dim=1)
    return _match_input_type(scores, logits)


def maxlogit(logits: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Return the negative largest raw logit in each row."""
    scores = -_as_logits_tensor(logits).amax(dim=1)
    return _match_input_type(scores, logits)


def energy(
    logits: np.ndarray | torch.Tensor, temperature=_UNSET_TEMPERATURE, *, T=_UNSET_TEMPERATURE
) -> np.ndarray | torch.Tensor:
    """Return negative logsumexp using temperature (also T, default 1)."""
    logits_tensor = _as_logits_tensor(logits)
    temperature = _resolve_temperature(temperature, T)
    scaled, row_max = _scaled_logits(logits_tensor, temperature)
    lse = torch.logsumexp(scaled, dim=1)
    score = -row_max - temperature * lse
    finite = torch.isfinite(score)
    if not finite.all():
        # A large correction can overflow before it cancels a negative maximum.
        half_score = -row_max * 0.5 - (temperature * 0.5) * lse
        score = torch.where(finite, score, half_score * 2)
        if not torch.isfinite(score).all():
            raise OverflowError("Energy score is outside the finite floating-point range.")
    return _match_input_type(score, logits)
