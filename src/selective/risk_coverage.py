"""Descriptive risk-coverage curves and AURC (protocol sections 5 and 6).

Inputs are generic so the mixed-stream analysis can reuse them: a confidence
vector (higher = accept), a binary error vector (1 = failure; SVHN samples are
always errors in the mixed stream) and unique integer sample IDs for tie order.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np


@dataclass(frozen=True)
class RiskCoverageCurve:
    coverage: np.ndarray  # k / N for k = 1..N
    risk: np.ndarray  # cumulative errors / k
    order: np.ndarray  # sample positions in ranking order

    @property
    def aurc(self) -> float:
        return float(self.risk.mean())

    def risk_at(self, target_coverage):
        """Prefix risk at k = ceil(target * N); returns (risk, realized coverage)."""
        if not 0 < target_coverage <= 1:
            raise ValueError("target_coverage must be in (0, 1].")
        k = ceil(target_coverage * self.risk.size)
        return float(self.risk[k - 1]), float(self.coverage[k - 1])


def risk_coverage_curve(confidence, errors, sample_ids=None):
    """Sort by decreasing confidence, exact ties by ascending sample ID."""
    confidence = np.asarray(confidence, dtype=np.float64)
    errors = np.asarray(errors)
    if confidence.ndim != 1 or not confidence.size or not np.isfinite(confidence).all():
        raise ValueError("confidence must be a non-empty finite 1D array.")
    if errors.shape != confidence.shape or not np.isin(errors, (0, 1)).all():
        raise ValueError("errors must be a binary vector matching confidence.")
    if sample_ids is None:
        sample_ids = np.arange(confidence.size)
    sample_ids = np.asarray(sample_ids)
    if sample_ids.shape != confidence.shape or len(np.unique(sample_ids)) != sample_ids.size:
        raise ValueError("sample_ids must be unique and match confidence.")
    order = np.lexsort((sample_ids, -confidence))
    k = np.arange(1, confidence.size + 1)
    risk = np.cumsum(errors[order].astype(np.float64)) / k
    return RiskCoverageCurve(k / confidence.size, risk, order)


def aurc(confidence, errors, sample_ids=None):
    return risk_coverage_curve(confidence, errors, sample_ids).aurc


def optimal_aurc(errors):
    """AURC of an oracle that ranks every correct sample before every error."""
    errors = np.asarray(errors).astype(np.float64)
    ordered = np.sort(errors)
    return float((np.cumsum(ordered) / np.arange(1, errors.size + 1)).mean())


def excess_aurc(confidence, errors, sample_ids=None):
    """E-AURC = AURC - optimal AURC; removes the effect of the base error rate."""
    return aurc(confidence, errors, sample_ids) - optimal_aurc(errors)
