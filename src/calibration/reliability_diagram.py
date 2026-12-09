"""Reliability diagrams: empirical accuracy versus mean confidence with bin counts."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.calibration.metrics import ECE_BINS, expected_calibration_error, probabilities, reliability_bins


def _panel(axis, logits, labels, temperature, title, n_bins=ECE_BINS):
    p = probabilities(logits, temperature)
    confidence, correct = p.max(axis=1), p.argmax(axis=1) == labels
    bins = reliability_bins(confidence, correct, n_bins)
    width = 1.0 / n_bins
    centers = bins["lower"] + width / 2
    used = bins["count"] > 0
    axis.bar(centers[used], bins["accuracy"][used], width=width * 0.95,
             color="#4C78A8", edgecolor="white", label="Accuracy")
    axis.bar(centers[used], (bins["confidence"] - bins["accuracy"])[used], width=width * 0.95,
             bottom=bins["accuracy"][used], color="#E45756", alpha=0.35, label="Gap to confidence")
    axis.plot([0, 1], [0, 1], color="0.3", linestyle="--", linewidth=1, label="Perfect calibration")
    for x, y, count in zip(centers[used], bins["accuracy"][used], bins["count"][used]):
        axis.text(x, min(y + 0.02, 0.97), str(count), ha="center", va="bottom", fontsize=6, rotation=90)
    ece = expected_calibration_error(confidence, correct, n_bins)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Confidence", ylabel="Accuracy",
             title=f"{title}\nT={temperature:.3f}, ECE={ece:.4f}")
    axis.legend(frameon=False, fontsize=7, loc="upper left")


def plot_reliability(path, panels, n_bins=ECE_BINS):
    """panels: list of (logits, labels, temperature, title); written as one PNG row."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(4.6 * len(panels), 4.6), layout="constrained")
    for axis, (logits, labels, temperature, title) in zip(np.atleast_1d(figure.subplots(1, len(panels))), panels):
        _panel(axis, logits, labels, temperature, title, n_bins)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    return path
