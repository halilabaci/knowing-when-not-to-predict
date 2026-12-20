"""Reproduce the five confidence scores and paired comparisons in paper v4."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

SCORES = ("MSP", "MSP_fitted", "MaxLogit", "Energy", "Energy_fitted")
TARGETS = (20, 50, 80, 90, 95)
# Integer tenths of total mass. Exclude the all-SVHN corner (every input fails).
GRID = [(i, 10 - i - j, j) for j in range(10) for i in range(11 - j)]


def probabilities(logits, temperature):
    peak = logits.max(axis=1)
    exp = np.exp((logits - peak[:, None]) / temperature)
    total = exp.sum(axis=1)
    # Negative energy is an acceptance score, so higher always means more ID-like.
    return exp / total[:, None], peak + temperature * np.log(total)


def calibration(p, labels):
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == labels
    true = p[np.arange(len(labels)), labels]
    bins = np.minimum((15 * conf).astype(int), 14)
    ece = abs(np.bincount(bins, weights=correct - conf)).sum() / len(labels)
    return (correct.mean(), conf.mean(), ece, -np.log(true).mean(),
            (1 - 2 * true + (p * p).sum(axis=1)).mean())


def ranking(scores, errors):
    ranks = np.arange(1, len(errors) + 1)
    risk = errors[np.argsort(-scores, kind="stable")].cumsum() / ranks
    oracle = np.maximum(ranks - (~errors).sum(), 0) / ranks
    return (risk.mean(), risk.mean() - oracle.mean(),
            risk[int(np.ceil(.8 * len(errors))) - 1],
            risk[int(np.ceil(.9 * len(errors))) - 1])


def ood(clean, svhn):
    """Table II. OOD is positive. Include ties at the 95% recall boundary."""
    positive = np.arange(len(clean) + len(svhn)) >= len(clean)
    anomaly = -np.r_[clean, svhn]
    cutoff = np.sort(svhn)[int(np.ceil(.95 * len(svhn))) - 1]
    return (roc_auc_score(positive, anomaly),
            average_precision_score(positive, anomaly),
            (clean <= cutoff).mean())


def threshold(validation, percent):
    return np.sort(validation)[::-1][int(np.ceil(len(validation) * percent / 100)) - 1]


def frozen(scores, errors, cutoff):
    accept = scores >= cutoff
    return accept.mean(), errors[accept].mean() if accept.any() else np.nan


def correlation(pairs):
    # Exclude the clean test point. Use the 15 corruption conditions only.
    return spearmanr(*np.asarray(pairs)[1:].T).statistic


def weighted_aurc(scores, errors, sizes, grid=GRID):
    """Sort once, then integrate prefix risks against each input's mass."""
    order = np.argsort(-scores, kind="stable")
    group = np.repeat(np.arange(3), sizes)[order]
    incorrect = errors[order]
    values = []
    for weights in np.asarray(grid) / (10 * np.asarray(sizes)):
        mass = weights[group]
        covered = mass.cumsum()
        covered[covered == 0] = 1  # zero-mass prefixes contribute zero
        values.append((mass * (mass * incorrect).cumsum() / covered).sum())
    return np.asarray(values)


def _paired_change(order, errors, counts, integral):
    # An error at rank i contributes sum_{k>=i} 1/(n*k) to AURC.
    # Use a prefix integral of these weights to handle repeated copies in O(1).
    result = np.zeros(2)
    for j in range(4):
        total = 0.0
        end = 0
        for index in order[j]:
            start = end
            end += counts[index]
            if errors[index]:
                total += integral[end] - integral[start]
        result[j // 2] += total if j % 2 else -total
    return result


try:
    from numba import njit
except ImportError:
    def paired_change(order, errors, counts, integral):
        result = []
        for indices in order:
            repeats = counts[indices]
            ends = repeats.cumsum()
            result.append((integral[ends] - integral[ends - repeats])[errors[indices]].sum())
        return np.subtract(result[1::2], result[::2])
else:
    paired_change = njit(nogil=True)(_paired_change)


def draw_counts(rng, sources, versions, n_ood):
    counts = np.bincount(rng.integers(sources, size=sources), minlength=sources)
    if not n_ood:
        return counts
    extra = np.bincount(rng.integers(n_ood, size=n_ood), minlength=n_ood)
    return np.concatenate((np.tile(counts, versions), extra))


def bootstrap(scores, errors, draws, mixed):
    """Reuse source-level draws across models and temperatures (Table VI)."""
    rng = np.random.Generator(np.random.PCG64(2026 if mixed else 2025))
    order = np.argsort(-scores[[0, 1, 3, 4]], axis=1, kind="stable")
    n = len(errors)
    weights = (1 / np.arange(1, n + 1))[::-1].cumsum()[::-1] / n
    integral = np.r_[0., weights.cumsum()]
    changes = np.empty((draws, 2))
    for i in range(draws):
        counts = draw_counts(rng, 10000, 16 if mixed else 1, 26032 if mixed else 0)
        changes[i] = paired_change(order, errors, counts, integral)
    return np.quantile(changes, [.025, .975], axis=0).T
