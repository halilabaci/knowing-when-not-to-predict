import csv

import numpy as np
from PIL import Image
import pytest

from src.common.utils import save_logits
from src.ood import evaluate
from src.ood.metrics import evaluate_scores


def test_perfect_separation():
    result = evaluate_scores([0.2, 0.1], [0.5, 0.6, 0.7])

    assert result.auroc == result.aupr_out == 1
    assert result.fpr95 == 0
    assert result.id_acceptance == 1
    np.testing.assert_array_equal(result.roc_fpr[[0, -1]], [0, 1])
    np.testing.assert_array_equal(result.roc_tpr[[0, -1]], [0, 1])


def test_reversed_ranking():
    result = evaluate_scores([4, 3, 5], [2, 1])

    assert result.auroc == 0
    assert result.aupr_out == pytest.approx((1 / 4 + 2 / 5) / 2)
    assert result.fpr95 == result.id_acceptance == 1


def test_constant_scores_use_ood_prevalence_for_average_precision():
    result = evaluate_scores(np.ones(7), np.ones(3))

    assert result.auroc == 0.5
    assert result.aupr_out == pytest.approx(0.3)
    assert result.fpr95 == result.id_acceptance == 1


@pytest.mark.parametrize("last_id, realized", [(19, 0.95), (18, 1.0)])
def test_fpr95_accepts_threshold_ties_in_both_populations(last_id, realized):
    id_scores = [last_id, *range(18, -1, -1)]
    result = evaluate_scores(id_scores, [17, 18, 18.01, 20])

    assert result.fpr95_threshold == 18
    assert result.id_acceptance == realized
    assert result.fpr95 == 0.5


@pytest.mark.parametrize("bad", [[], [[0.0]], 0.0, [np.nan], [np.inf], [0j], ["0"], [True]])
def test_rejects_invalid_scores_in_either_population(bad):
    with pytest.raises(ValueError, match="ID scores must be"):
        evaluate_scores(bad, [0.0])
    with pytest.raises(ValueError, match="OOD scores must be"):
        evaluate_scores([0.0], bad)


def test_evaluation_uses_ood_score_direction_and_exports_reports(tmp_path):
    id_path = tmp_path / "clean.npz"
    ood_path = tmp_path / "svhn.npz"
    results = tmp_path / "results"
    id_logits = np.zeros((3, 10), dtype=np.float32)
    id_logits[:, 0] = [8, 9, 10]
    ood_logits = np.zeros((2, 10), dtype=np.float32)
    save_logits(id_path, id_logits, [4, 2, 8], [0, 1, 2])
    save_logits(ood_path, ood_logits, [9, 3], [0, 1])
    original_inputs = id_path.read_bytes(), ood_path.read_bytes()

    assert evaluate.main([
        "--id-logits", str(id_path), "--ood-logits", str(ood_path), "--results-root", str(results),
    ]) == 0

    with (results / "tables/ood_seed42.csv").open(encoding="utf-8", newline="") as file:
        rows = {row["method"]: row for row in csv.DictReader(file)}
    assert set(rows) == {"MSP", "MaxLogit", "Energy"}
    assert float(rows["MaxLogit"]["fpr95_threshold"]) == -8.0
    for row in rows.values():
        assert float(row["temperature"]) == 1
        assert float(row["auroc"]) == float(row["aupr_out"]) == 1
        assert float(row["fpr95"]) == 0
        assert float(row["id_acceptance"]) == 1
        assert float(row["ood_prevalence"]) == 0.4
        assert (int(row["id_count"]), int(row["ood_count"])) == (3, 2)
    for name in ("ood_roc_seed42.png", "ood_score_distributions_seed42.png"):
        with Image.open(results / "figures" / name) as figure:
            assert figure.format == "PNG"
            figure.verify()
    assert (id_path.read_bytes(), ood_path.read_bytes()) == original_inputs


def test_evaluation_rejects_bad_logits_before_creating_reports(tmp_path):
    id_path = tmp_path / "clean.npz"
    ood_path = tmp_path / "svhn.npz"
    results = tmp_path / "results"
    save_logits(id_path, np.zeros((1, 10), dtype=np.float32), [0], [0])
    np.savez(ood_path, logits=np.full((1, 10), np.nan), labels=[0], sample_ids=[0])

    with pytest.raises(ValueError, match="finite"):
        evaluate.evaluate_ood(id_path, ood_path, results)

    assert not results.exists()
