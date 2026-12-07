"""Shared, lightweight validation and serialization for raw model outputs."""
from pathlib import Path
import numpy as np

def validate_logits(logits, labels, sample_ids):
    logits, labels, sample_ids = map(np.asarray, (logits, labels, sample_ids))
    n = len(logits)
    if logits.shape != (n, 10) or labels.shape != (n,) or sample_ids.shape != (n,):
        raise ValueError("Expected logits (N,10), labels (N,), sample_ids (N,).")
    if not n or not np.isfinite(logits).all():
        raise ValueError("Logits must be non-empty and finite.")
    if not np.issubdtype(labels.dtype, np.integer) or not np.issubdtype(sample_ids.dtype, np.integer):
        raise ValueError("Labels and sample IDs must be integers.")
    if (labels < 0).any() or (labels > 9).any():
        raise ValueError("Expected dataset labels in 0..9.")
    if len(np.unique(sample_ids)) != n:
        raise ValueError("Sample IDs must be unique within each file.")
    return logits.astype(np.float32), labels.astype(np.int64), sample_ids.astype(np.int64)

def save_logits(path, logits, labels, sample_ids):
    logits, labels, sample_ids = validate_logits(logits, labels, sample_ids)
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Expected an .npz path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, logits=logits, labels=labels, sample_ids=sample_ids)

def load_logits(path):
    with np.load(path, allow_pickle=False) as data:
        return validate_logits(data["logits"], data["labels"], data["sample_ids"])
