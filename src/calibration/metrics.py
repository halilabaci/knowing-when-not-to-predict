"""Top-label calibration metrics for raw logits (experiment protocol section 2).

All functions take raw logits of shape (N, K) and integer labels of shape (N,).
Probabilities are p = softmax(z / T) with a positive temperature T (default 1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import log_softmax

ECE_BINS = 15


def _check_logits(logits, labels=None):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("logits must be a non-empty finite array of shape (N, K).")
    if labels is None:
        return logits, None
    labels = np.asarray(labels)
    if labels.shape != (len(logits),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be integers with shape (N,).")
    if (labels < 0).any() or (labels >= logits.shape[1]).any():
        raise ValueError("labels must index a logit column.")
    return logits, labels


def _check_temperature(temperature):
    temperature = float(temperature)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive number.")
    return temperature


def log_probabilities(logits, temperature=1.0):
    """Numerically stable log softmax(z / T)."""
    logits, _ = _check_logits(logits)
    return log_softmax(logits / _check_temperature(temperature), axis=1)


def probabilities(logits, temperature=1.0):
    return np.exp(log_probabilities(logits, temperature))


def bin_indices(confidence, n_bins=ECE_BINS):
    """Equal-width bins [0, 1/B], (1/B, 2/B], ..., ((B-1)/B, 1]."""
    confidence = np.asarray(confidence, dtype=np.float64)
    if confidence.ndim != 1 or ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("confidence must be a 1D array in [0, 1].")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, n_bins - 1)


def reliability_bins(confidence, correct, n_bins=ECE_BINS):
    """Per-bin count, empirical accuracy and mean confidence (NaN for empty bins)."""
    confidence = np.asarray(confidence, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    if correct.shape != confidence.shape:
        raise ValueError("confidence and correct must have the same shape.")
    index = bin_indices(confidence, n_bins)
    counts = np.bincount(index, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        accuracy = np.bincount(index, weights=correct, minlength=n_bins) / counts
        mean_confidence = np.bincount(index, weights=confidence, minlength=n_bins) / counts
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return {"lower": edges[:-1], "upper": edges[1:], "count": counts,
            "accuracy": accuracy, "confidence": mean_confidence}


def expected_calibration_error(confidence, correct, n_bins=ECE_BINS):
    """Top-label ECE: sum over non-empty bins of (count / N) * |accuracy - confidence|."""
    bins = reliability_bins(confidence, correct, n_bins)
    used = bins["count"] > 0
    weights = bins["count"][used] / bins["count"].sum()
    return float(np.sum(weights * np.abs(bins["accuracy"][used] - bins["confidence"][used])))


def negative_log_likelihood(logits, labels, temperature=1.0):
    """Mean negative log probability of the true class."""
    logits, labels = _check_logits(logits, labels)
    log_p = log_probabilities(logits, temperature)
    return float(-log_p[np.arange(len(labels)), labels].mean())


def brier_score(logits, labels, temperature=1.0):
    """Multiclass Brier: mean over samples of the summed squared error (not divided by K)."""
    logits, labels = _check_logits(logits, labels)
    p = probabilities(logits, temperature)
    p[np.arange(len(labels)), labels] -= 1.0
    return float(np.sum(p**2, axis=1).mean())


@dataclass(frozen=True)
class CalibrationSummary:
    count: int
    temperature: float
    accuracy: float
    mean_confidence: float
    confidence_correct: float
    confidence_incorrect: float
    gap: float  # mean confidence minus accuracy (positive = overconfident)
    ece: float
    nll: float
    brier: float

    def as_dict(self):
        return asdict(self)


def calibration_summary(logits, labels, temperature=1.0, n_bins=ECE_BINS):
    logits, labels = _check_logits(logits, labels)
    p = probabilities(logits, temperature)
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == labels
    accuracy = float(correct.mean())
    mean_conf = float(confidence.mean())
    return CalibrationSummary(
        count=len(labels),
        temperature=float(temperature),
        accuracy=accuracy,
        mean_confidence=mean_conf,
        confidence_correct=float(confidence[correct].mean()) if correct.any() else float("nan"),
        confidence_incorrect=float(confidence[~correct].mean()) if (~correct).any() else float("nan"),
        gap=mean_conf - accuracy,
        ece=expected_calibration_error(confidence, correct, n_bins),
        nll=negative_log_likelihood(logits, labels, temperature),
        brier=brier_score(logits, labels, temperature),
    )
