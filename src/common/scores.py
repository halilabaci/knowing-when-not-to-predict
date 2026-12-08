"""Shared raw-logit OOD scores; larger values indicate more likely OOD.

MSP and Energy accept a positive scalar temperature. MaxLogit is defined on
unscaled raw logits. For selective classification use 1-msp, -maxlogit, -energy.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp, softmax


def _as_logits(logits: np.ndarray) -> np.ndarray:
    """Validate the common CIFAR-10 raw-logit array contract."""
    values = np.asarray(logits)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != 10:
        raise ValueError("Expected non-empty logits with shape (N, 10).")
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError("Logits must be finite real numbers.")
    return values.astype(np.float64, copy=False)


def _temperature(T: float) -> float:
    t = np.asarray(T)
    if t.ndim != 0 or t.dtype.kind not in "fiu" or not np.isfinite(t) or t <= 0:
        raise ValueError("T must be a finite positive scalar.")
    return float(t)


def _scaled(logits: np.ndarray, T: float) -> tuple[np.ndarray, float]:
    z = _as_logits(logits)
    t = _temperature(T)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        scaled = z / t
    if not np.isfinite(scaled).all():
        raise ValueError("Temperature scaling produced non-finite logits.")
    return scaled, t


def msp(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Return 1 - max softmax(logits / T) per sample (high = OOD)."""
    scaled, _ = _scaled(logits, T)
    return 1.0 - np.max(softmax(scaled, axis=1), axis=1)


def maxlogit(logits: np.ndarray) -> np.ndarray:
    """Return negative maximum raw logit per sample (high = OOD)."""
    return -np.max(_as_logits(logits), axis=1)


def energy(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Return -T * logsumexp(logits / T) per sample (high = OOD)."""
    scaled, t = _scaled(logits, T)
    with np.errstate(over="ignore", invalid="ignore"):
        result = -t * logsumexp(scaled, axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Energy calculation produced non-finite scores.")
    return result
