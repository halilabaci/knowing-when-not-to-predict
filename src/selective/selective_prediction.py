"""Confidence thresholding for selective classification (protocol section 5).

Confidence is "higher = accept". It is derived from the shared OOD scores in
src.common.scores (which are "higher = OOD") by flipping the sign:
MSP -> 1 - msp(z, T), MaxLogit -> -maxlogit(z), Energy -> -energy(z, T).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil

import numpy as np

from src.common.scores import energy, maxlogit, msp

SCORES = ("msp", "maxlogit", "energy")
TEMPERATURE_DEPENDENT = {"msp": True, "maxlogit": False, "energy": True}


def confidence_score(logits, score, temperature=1.0):
    """Selective confidence (higher = more confident) for one shared score."""
    logits = np.ascontiguousarray(logits, dtype=np.float64)
    if score == "msp":
        values = 1.0 - msp(logits, T=temperature)
    elif score == "maxlogit":
        values = -maxlogit(logits)  # invariant to T by definition
    elif score == "energy":
        values = -energy(logits, T=temperature)
    else:
        raise ValueError(f"Unknown score {score!r}; expected one of {SCORES}.")
    return np.asarray(values, dtype=np.float64)


def _vector(values, name):
    values = np.asarray(values)
    if values.ndim != 1 or not values.size:
        raise ValueError(f"{name} must be a non-empty 1D array.")
    return values


def select_threshold(confidence, target_coverage):
    """Threshold = k-th largest confidence, k = ceil(target * N); ties are all accepted."""
    confidence = _vector(confidence, "confidence").astype(np.float64)
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1].")
    k = ceil(target_coverage * confidence.size)
    threshold = float(np.sort(confidence)[::-1][k - 1])
    return threshold, float(np.mean(confidence >= threshold))


@dataclass(frozen=True)
class SelectiveResult:
    threshold: float
    count: int
    accepted: int
    coverage: float
    selective_accuracy: float  # NaN when nothing is accepted
    risk: float  # NaN when nothing is accepted

    def as_dict(self):
        return asdict(self)


def selective_metrics(confidence, correct, threshold):
    """Accept when confidence >= threshold; risk = accepted errors / accepted."""
    confidence = _vector(confidence, "confidence").astype(np.float64)
    correct = _vector(correct, "correct").astype(bool)
    if correct.shape != confidence.shape:
        raise ValueError("confidence and correct must have the same shape.")
    accept = confidence >= threshold
    accepted = int(accept.sum())
    if accepted:
        accuracy = float(correct[accept].mean())
        risk = 1.0 - accuracy
    else:
        accuracy = risk = float("nan")
    return SelectiveResult(float(threshold), confidence.size, accepted,
                           accepted / confidence.size, accuracy, risk)
