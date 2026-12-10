import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.plot_confidence_severity import confidence_figure
from src.calibration.metrics import (
    bin_indices,
    brier_score,
    calibration_summary,
    expected_calibration_error,
    negative_log_likelihood,
)
from src.calibration.temperature_scaling import fit_temperature, load_temperature, write_temperature_json


def test_bin_edges_are_closed_on_the_right():
    # [0, 1/15], (1/15, 2/15], ..., (14/15, 1]
    assert bin_indices([0.0, 1 / 15, 1 / 15 + 1e-9, 1.0]).tolist() == [0, 0, 1, 14]


def test_ece_zero_when_accuracy_matches_confidence():
    confidence = np.full(10, 0.8)
    correct = np.array([1] * 8 + [0] * 2)
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.0)


def test_ece_one_when_fully_confident_and_always_wrong():
    assert expected_calibration_error(np.ones(5), np.zeros(5)) == pytest.approx(1.0)


def test_ece_weights_bins_by_count_and_skips_empty_bins():
    confidence = np.array([0.95, 0.95, 0.95, 0.55])
    correct = np.array([1, 1, 0, 1])
    expected = 3 / 4 * abs(2 / 3 - 0.95) + 1 / 4 * abs(1 - 0.55)
    assert expected_calibration_error(confidence, correct) == pytest.approx(expected)


def test_uniform_logits_give_log_k_nll_and_known_brier():
    logits, labels = np.zeros((4, 10)), np.array([0, 3, 5, 9])
    assert negative_log_likelihood(logits, labels) == pytest.approx(math.log(10))
    assert brier_score(logits, labels) == pytest.approx(1 - 1 / 10)


def test_confident_correct_prediction_has_near_zero_brier_and_nll():
    logits = np.array([[50.0, 0.0, 0.0]])
    assert brier_score(logits, np.array([0])) == pytest.approx(0.0, abs=1e-12)
    assert negative_log_likelihood(logits, np.array([0])) == pytest.approx(0.0, abs=1e-12)


def test_temperature_recovers_known_scaling():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2, size=(20000, 10))
    p = np.exp(true_logits - true_logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    labels = np.array([rng.choice(10, p=row) for row in p])
    temperature = fit_temperature(3.0 * true_logits, labels)  # overconfident by a factor of 3
    assert temperature == pytest.approx(3.0, rel=0.05)
    assert negative_log_likelihood(3 * true_logits, labels, temperature) < negative_log_likelihood(3 * true_logits, labels)


def test_summary_accuracy_is_unchanged_by_temperature():
    rng = np.random.default_rng(1)
    logits, labels = rng.normal(size=(500, 10)), rng.integers(0, 10, 500)
    assert calibration_summary(logits, labels, 1.0).accuracy == calibration_summary(logits, labels, 2.5).accuracy


def test_temperature_json_round_trip_and_checkpoint_guard(tmp_path):
    rng = np.random.default_rng(2)
    logits, labels = rng.normal(size=(50, 10)), rng.integers(0, 10, 50)
    val_path = tmp_path / "val_logits.npz"
    np.savez(val_path, logits=logits)
    out = tmp_path / "temperature.json"
    write_temperature_json(out, 1.7, logits, labels, validation_path=val_path, checkpoint_sha256="abc", seed=42)
    assert json.loads(out.read_text())["fit_split"] == "validation"
    assert load_temperature(out, "abc") == pytest.approx(1.7)
    with pytest.raises(ValueError):
        load_temperature(out, "different")


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_non_positive_temperature_is_rejected(bad):
    with pytest.raises(ValueError):
        negative_log_likelihood(np.zeros((1, 3)), np.array([0]), bad)


def test_confidence_severity_plots_both_temperatures_from_calibration_csv():
    path = Path(__file__).resolve().parents[1] / "results/tables/calibration_seed42.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    figure = confidence_figure(path)
    assert [axis.get_title() for axis in figure.axes] == ["Gaussian Noise", "Motion Blur", "Fog"]
    for corruption, axis in zip(("gaussian_noise", "motion_blur", "fog"), figure.axes, strict=True):
        for source, line in zip(("T=1", "validation_T"), axis.lines, strict=True):
            clean = next(row for row in rows if row["dataset"] == "cifar10" and row["corruption"] == "clean"
                         and row["severity"] == "0" and row["temperature_source"] == source)
            by_severity = {int(row["severity"]): row["mean_confidence"] for row in rows
                           if row["dataset"] == "cifar10c" and row["corruption"] == corruption
                           and row["temperature_source"] == source}
            np.testing.assert_array_equal(line.get_xdata(), range(6))
            expected = [clean["mean_confidence"], *(by_severity[s] for s in range(1, 6))]
            np.testing.assert_array_equal(line.get_ydata(), list(map(float, expected)))
    legend = [entry.get_text() for entry in figure.legends[0].get_texts()]
    validation = next(row for row in rows if row["dataset"] == "cifar10" and row["temperature_source"] == "validation_T")
    assert legend == ["T=1", f"Validation T={float(validation['temperature']):.4f}"]
