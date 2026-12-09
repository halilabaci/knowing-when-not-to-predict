"""Load the labeled evaluation conditions and apply a frozen validation temperature."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.calibration.metrics import calibration_summary
from src.common.utils import load_logits

CORRUPTIONS = ("gaussian_noise", "motion_blur", "fog")
SEVERITIES = (1, 2, 3, 4, 5)


def labeled_conditions(output_root):
    """Yield (dataset, corruption, severity, path) for clean test and the 15 corruptions."""
    output_root = Path(output_root)
    yield "cifar10", "clean", 0, output_root / "test_logits.npz"
    for corruption in CORRUPTIONS:
        for severity in SEVERITIES:
            yield "cifar10c", corruption, severity, output_root / "corruptions" / f"{corruption}_s{severity}.npz"


def load_conditions(output_root):
    """Load all 16 labeled conditions and check IDs/labels against the clean test export."""
    conditions = []
    clean_ids = clean_labels = None
    for dataset, corruption, severity, path in labeled_conditions(output_root):
        logits, labels, ids = load_logits(path)
        if clean_ids is None:
            order = np.argsort(ids)
            clean_ids, clean_labels = ids[order], labels[order]
        else:
            order = np.argsort(ids)
            if not np.array_equal(ids[order], clean_ids) or not np.array_equal(labels[order], clean_labels):
                raise ValueError(f"{path} does not match the clean test IDs/labels.")
        conditions.append({"dataset": dataset, "corruption": corruption, "severity": severity,
                           "path": path, "logits": logits, "labels": labels, "sample_ids": ids})
    return conditions


def calibration_rows(conditions, temperatures):
    """One row per condition and temperature (e.g. {'T=1': 1.0, 'validation_T': 1.6})."""
    rows = []
    for condition in conditions:
        for name, temperature in temperatures.items():
            summary = calibration_summary(condition["logits"], condition["labels"], temperature)
            rows.append({"dataset": condition["dataset"], "corruption": condition["corruption"],
                         "severity": condition["severity"], "temperature_source": name,
                         **summary.as_dict()})
    return rows
