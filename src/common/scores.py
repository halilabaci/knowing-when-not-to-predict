"""Score floating-point logits of shape (N, K).

Each function returns an (N,) tensor on the input device. Larger values
indicate stronger OOD evidence.
"""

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

    scale = temperature
    limits = torch.finfo(logits.dtype)
    if temperature < limits.tiny or temperature > limits.max:
        # Keep extreme temperatures from rounding to zero or infinity in the input dtype.
        logits = logits.double()
        scale = logits.new_tensor(temperature)

    # Subtract the maximum before division so positive logits cannot overflow.
    row_max = logits.amax(dim=1, keepdim=True)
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
    return -row_max - temperature * torch.logsumexp(scaled, dim=1)
