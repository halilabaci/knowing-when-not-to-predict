"""Fit one positive temperature on clean validation logits by minimizing mean NLL.

The fitted value is frozen and reused unchanged for clean test, corruption and OOD
logits of the same model. Never fit on test or SVHN data (protocol section 2).
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from src.calibration.metrics import _check_logits, negative_log_likelihood

LOG_T_BOUNDS = (np.log(0.05), np.log(20.0))


def fit_temperature(logits, labels, bounds=LOG_T_BOUNDS):
    """Return the positive T minimizing validation NLL (bounded search over log T)."""
    logits, labels = _check_logits(logits, labels)
    result = minimize_scalar(
        lambda log_t: negative_log_likelihood(logits, labels, np.exp(log_t)),
        bounds=bounds, method="bounded", options={"xatol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Temperature fit failed: {result.message}")
    if np.isclose(result.x, bounds, atol=1e-4).any():
        raise RuntimeError("Fitted temperature hit the search bound; check the logits.")
    return float(np.exp(result.x))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_temperature_json(path, temperature, logits, labels, *, validation_path, checkpoint_sha256, seed):
    """Write the handoff file defined in docs/data_contract.md."""
    record = {
        "temperature": float(temperature),
        "fit_split": "validation",
        "fit_objective": "mean_nll",
        "seed": int(seed),
        "checkpoint_sha256": checkpoint_sha256,
        "validation_reference": {
            "path": Path(validation_path).as_posix(),
            "sha256": file_sha256(validation_path),
            "count": int(len(labels)),
        },
        "validation_nll_before": negative_log_likelihood(logits, labels, 1.0),
        "validation_nll_after": negative_log_likelihood(logits, labels, temperature),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def load_temperature(path, checkpoint_sha256=None, *, seed=None):
    record = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    temperature = record.get("temperature") if isinstance(record, dict) else None
    if (type(temperature) not in (int, float) or not np.isfinite(float(temperature))
            or temperature <= 0 or record.get("fit_split") != "validation"):
        raise ValueError("temperature.json must hold a positive T fitted on validation.")
    if checkpoint_sha256 and record.get("checkpoint_sha256") != checkpoint_sha256:
        raise ValueError("temperature.json belongs to a different checkpoint.")
    if seed is not None and record.get("seed") != seed:
        raise ValueError("temperature.json belongs to a different seed.")
    return float(temperature)
