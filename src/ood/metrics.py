"""Evaluate scores oriented so higher values indicate OOD."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from sklearn.metrics import auc, average_precision_score, roc_curve


ID_ACCEPTANCE_TARGET = 0.95


@dataclass(frozen=True)
class OODMetrics:
    auroc: float
    aupr_out: float
    fpr95: float
    id_acceptance: float
    fpr95_threshold: float
    roc_fpr: np.ndarray
    roc_tpr: np.ndarray


def _score_vector(scores, name: str) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim != 1 or not scores.size or scores.dtype.kind not in "iuf" or not np.isfinite(scores).all():
        raise ValueError(f"{name} scores must be a non-empty 1D array of finite real numbers.")
    return scores


def evaluate_scores(id_scores, ood_scores) -> OODMetrics:
    """Report OOD-positive metrics and the descriptive 95% ID acceptance point."""
    id_scores = _score_vector(id_scores, "ID")
    ood_scores = _score_vector(ood_scores, "OOD")
    targets = np.repeat([0, 1], [id_scores.size, ood_scores.size])
    scores = np.concatenate((id_scores, ood_scores))
    roc_fpr, roc_tpr, _ = roc_curve(targets, scores, pos_label=1)

    rank = ceil(ID_ACCEPTANCE_TARGET * id_scores.size)
    threshold = np.sort(id_scores)[rank - 1]
    return OODMetrics(
        auroc=float(auc(roc_fpr, roc_tpr)),
        aupr_out=float(average_precision_score(targets, scores, pos_label=1)),
        fpr95=float(np.mean(ood_scores <= threshold)),
        id_acceptance=float(np.mean(id_scores <= threshold)),
        fpr95_threshold=float(threshold),
        roc_fpr=roc_fpr,
        roc_tpr=roc_tpr,
    )
