import numpy as np
import pytest

from scripts import run_mixed_ensemble as experiment
from src.common.utils import save_logits


def test_alignment_restores_original_ids_and_rejects_missing_ids(tmp_path):
    path = tmp_path / "shift.npz"
    shuffled_logits = np.stack((np.ones(10), np.zeros(10)))
    save_logits(path, shuffled_logits, [3, 7], [1, 0])
    logits, labels = experiment.aligned_logits(path, 2)
    np.testing.assert_array_equal(logits, shuffled_logits[::-1])
    np.testing.assert_array_equal(labels, [7, 3])

    save_logits(path, shuffled_logits, [3, 7], [2, 0])
    with pytest.raises(ValueError, match="original test IDs"):
        experiment.aligned_logits(path, 2)


def test_mixed_ensemble_averages_probabilities_and_counts_all_svhn_as_errors(monkeypatch):
    monkeypatch.setattr(experiment, "CLEAN_COUNT", 1)
    monkeypatch.setattr(experiment, "CORRUPTION_COUNT", 1)
    monkeypatch.setattr(experiment, "SVHN_COUNT", 1)
    monkeypatch.setattr(experiment, "LABELED_COUNT", 2)
    monkeypatch.setattr(experiment, "TOTAL_COUNT", 3)
    labels = np.array([1, 1, 0])
    weak = np.full((3, 10), -10.0)
    weak[:2, :2] = [0, 3]
    weak[2, :2] = [5, 0]
    extreme = weak.copy()
    extreme[:2, :2] = [30, 0]
    bundles = [
        experiment.Bundle(f"checkpoint{seed}", 1.5, logits, labels)
        for seed, logits in zip(experiment.SEEDS, (weak, weak, extreme), strict=True)
    ]
    rows, curves = experiment.evaluate(bundles)

    assert len(rows) == len(curves) == 16
    assert rows[-1]["model"] == "ensemble"
    assert rows[-1]["method"] == "msp"
    assert rows[-1]["clean_accuracy"] == 1
    assert rows[-1]["full_coverage_risk"] == pytest.approx(1 / 3)
    assert rows[-1]["mixed_aurc"] == pytest.approx((1 + 1 / 2 + 1 / 3) / 3)
    assert np.mean([bundle.logits for bundle in bundles], axis=0).argmax(axis=1)[0] == 0

    summary = experiment.summarize(rows)
    raw_msp = next(row for row in summary if (row["model"], row["method"], row["temperature_source"])
                   == ("individual", "msp", "raw"))
    assert raw_msp["models"] == 3
    assert raw_msp["clean_accuracy_std"] == pytest.approx(np.std([1, 1, 0], ddof=1))
    assert summary[-1]["clean_accuracy_std"] == ""


def test_evaluation_rejects_different_aligned_labels():
    logits = np.zeros((2, 10))
    first = experiment.Bundle("a", 1.5, logits, np.array([0, 1]))
    other = experiment.Bundle("b", 1.5, logits, np.array([1, 0]))
    with pytest.raises(ValueError, match="labels differ across seeds"):
        experiment.evaluate([first, other, other])
