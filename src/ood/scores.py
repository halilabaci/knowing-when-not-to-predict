"""OOD scores for CIFAR-10 versus SVHN. Higher values indicate stronger OOD evidence."""
from src.common.scores import energy, maxlogit, msp

__all__ = ["energy", "maxlogit", "msp"]
