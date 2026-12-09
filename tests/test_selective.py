import math

import numpy as np
import pytest

from src.selective.risk_coverage import aurc, excess_aurc, optimal_aurc, risk_coverage_curve
from src.selective.selective_prediction import confidence_score, select_threshold, selective_metrics


def test_aurc_perfect_and_reversed_rankings():
    errors = np.array([0, 0, 1, 1])
    good = np.array([4.0, 3.0, 2.0, 1.0])  # errors ranked last
    assert aurc(good, errors) == pytest.approx((0 + 0 + 1 / 3 + 2 / 4) / 4)
    assert aurc(-good, errors) == pytest.approx((1 + 1 + 2 / 3 + 2 / 4) / 4)
    assert excess_aurc(good, errors) == pytest.approx(0.0)


def test_full_coverage_risk_equals_error_rate():
    rng = np.random.default_rng(0)
    errors = rng.integers(0, 2, 100)
    curve = risk_coverage_curve(rng.normal(size=100), errors)
    assert curve.risk[-1] == pytest.approx(errors.mean())
    assert curve.coverage[-1] == 1.0


def test_ties_are_ordered_by_ascending_sample_id():
    confidence = np.array([1.0, 1.0])
    errors = np.array([1, 0])
    # ID 7 (error) comes before ID 9 (correct) -> first prefix risk is 1.
    assert risk_coverage_curve(confidence, errors, np.array([7, 9])).risk.tolist() == [1.0, 0.5]
    assert risk_coverage_curve(confidence, errors, np.array([9, 7])).risk.tolist() == [0.0, 0.5]


def test_risk_at_uses_ceil_prefix():
    curve = risk_coverage_curve(np.arange(10.0)[::-1], np.array([0] * 8 + [1] * 2))
    assert curve.risk_at(0.8) == (0.0, 0.8)
    assert curve.risk_at(0.81) == pytest.approx((1 / 9, 0.9))


def test_optimal_aurc_has_no_errors_before_correct_samples():
    assert optimal_aurc(np.array([1, 0, 0])) == pytest.approx((0 + 0 + 1 / 3) / 3)


def test_threshold_accepts_all_ties():
    confidence = np.array([0.9, 0.8, 0.8, 0.8, 0.1])
    threshold, realized = select_threshold(confidence, 0.4)  # k = ceil(2) -> 0.8
    assert threshold == 0.8 and realized == pytest.approx(0.8)


def test_zero_coverage_gives_undefined_risk():
    result = selective_metrics(np.array([0.2, 0.3]), np.array([True, False]), threshold=0.9)
    assert result.accepted == 0 and result.coverage == 0.0
    assert math.isnan(result.risk) and math.isnan(result.selective_accuracy)


def test_selective_risk_counts_accepted_errors_only():
    result = selective_metrics(np.array([0.9, 0.8, 0.1]), np.array([True, False, False]), threshold=0.5)
    assert result.accepted == 2 and result.risk == pytest.approx(0.5)


@pytest.mark.parametrize("score", ["msp", "maxlogit", "energy"])
def test_confidence_is_higher_for_peaked_logits(score):
    logits = np.array([[8.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    confident, uniform = confidence_score(logits, score)
    assert confident > uniform


def test_maxlogit_confidence_ignores_temperature():
    logits = np.random.default_rng(3).normal(size=(20, 10))
    np.testing.assert_array_equal(confidence_score(logits, "maxlogit", 1.0), confidence_score(logits, "maxlogit", 3.0))
