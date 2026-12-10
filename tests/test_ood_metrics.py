import csv
import hashlib
import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from src.common.scores import energy, msp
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


@pytest.fixture
def ood_run(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "_ID_COUNT", 3)
    monkeypatch.setattr(evaluate, "_OOD_COUNT", 2)
    id_path, ood_path = tmp_path / "clean.npz", tmp_path / "svhn.npz"
    id_logits = np.zeros((3, 10), dtype=np.float32)
    id_logits[:, 0] = [8, 9, 10]
    ood_logits = np.zeros((2, 10), dtype=np.float32)
    save_logits(id_path, id_logits, [4, 2, 8], [0, 1, 2])
    save_logits(ood_path, ood_logits, [9, 3], [0, 1])

    checkpoint = tmp_path / "seed42.pth"
    checkpoint.write_bytes(b"synthetic checkpoint")
    checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    run = {
        "seed": 42, "checkpoint": checkpoint.as_posix(), "checkpoint_sha256": checkpoint_sha256,
        "output_inventory": {},
    }
    for key, dataset, path, count in (("test", "cifar10", id_path, 3), ("svhn", "svhn", ood_path, 2)):
        run["output_inventory"][key] = {
            "path": path.as_posix(), "dataset": dataset, "split": "test", "count": count,
            "checkpoint_sha256": checkpoint_sha256, "npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    temperature = {
        "seed": 42, "fit_split": "validation", "checkpoint_sha256": checkpoint_sha256,
        "temperature": 1.4718236181522855,
    }
    run_path, temperature_path = tmp_path / "run.json", tmp_path / "temperature.json"
    run_path.write_text(json.dumps(run), encoding="utf-8")
    temperature_path.write_text(json.dumps(temperature), encoding="utf-8")
    return SimpleNamespace(
        id_path=id_path, ood_path=ood_path, results=tmp_path / "results", checkpoint=checkpoint,
        run=run, run_path=run_path, temperature=temperature, temperature_path=temperature_path,
        id_logits=id_logits, ood_logits=ood_logits,
    )


def _run(ood_run):
    return evaluate.evaluate_ood(
        ood_run.id_path, ood_run.ood_path, ood_run.results,
        run_path=ood_run.run_path, temperature_path=ood_run.temperature_path,
    )


def _rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return {(row["method"], row["temperature_source"]): row for row in csv.DictReader(file)}


def test_evaluation_uses_ood_score_direction_and_exports_five_reports(ood_run):
    input_paths = (ood_run.id_path, ood_run.ood_path, ood_run.run_path, ood_run.temperature_path)
    original_inputs = [path.read_bytes() for path in input_paths]
    assert evaluate.main([
        "--id-logits", str(ood_run.id_path), "--ood-logits", str(ood_run.ood_path),
        "--results-root", str(ood_run.results), "--run-manifest", str(ood_run.run_path),
        "--temperature-json", str(ood_run.temperature_path),
    ]) == 0

    rows = _rows(ood_run.results / "tables/ood_seed42.csv")
    assert list(rows) == [
        ("MSP", "fixed"), ("MSP", "validation"), ("MaxLogit", "raw"),
        ("Energy", "fixed"), ("Energy", "validation"),
    ]
    assert float(rows["MaxLogit", "raw"]["fpr95_threshold"]) == -8.0
    for (_, source), row in rows.items():
        assert float(row["temperature"]) == (ood_run.temperature["temperature"] if source == "validation" else 1.0)
        assert row["seed"] == "42"
        assert row["checkpoint_sha256"] == ood_run.run["checkpoint_sha256"]
        assert row["id_npz_sha256"] == ood_run.run["output_inventory"]["test"]["npz_sha256"]
        assert row["ood_npz_sha256"] == ood_run.run["output_inventory"]["svhn"]["npz_sha256"]
        assert row["ood_checkpoint_provenance"] == "verified"
        assert float(row["auroc"]) == float(row["aupr_out"]) == 1
        assert float(row["fpr95"]) == 0
        assert float(row["id_acceptance"]) == 1
        assert float(row["ood_prevalence"]) == 0.4
        assert (int(row["id_count"]), int(row["ood_count"])) == (3, 2)
    for name in ("ood_roc_seed42.png", "ood_score_distributions_seed42.png"):
        with Image.open(ood_run.results / "figures" / name) as figure:
            assert figure.format == "PNG"
            figure.verify()
    assert [path.read_bytes() for path in input_paths] == original_inputs


def test_temperature_changes_msp_and_energy_but_not_maxlogit(ood_run, monkeypatch):
    monkeypatch.setattr(evaluate, "_plot_results", lambda *args: None)
    first = _rows(_run(ood_run))
    learned = ood_run.temperature["temperature"]
    for method, score in (("MSP", msp), ("Energy", energy)):
        for source, temperature in (("fixed", 1.0), ("validation", learned)):
            expected = evaluate_scores(score(ood_run.id_logits, T=temperature), score(ood_run.ood_logits, T=temperature))
            assert float(first[method, source]["fpr95_threshold"]) == expected.fpr95_threshold
        assert first[method, "fixed"]["fpr95_threshold"] != first[method, "validation"]["fpr95_threshold"]

    ood_run.temperature["temperature"] = 2.0
    ood_run.temperature_path.write_text(json.dumps(ood_run.temperature), encoding="utf-8")
    second = _rows(_run(ood_run))
    for case in (("MSP", "fixed"), ("Energy", "fixed"), ("MaxLogit", "raw")):
        assert first[case] == second[case]
    for case in (("MSP", "validation"), ("Energy", "validation")):
        assert first[case]["fpr95_threshold"] != second[case]["fpr95_threshold"]


@pytest.mark.parametrize("field, value, error", [
    ("temperature", 0, "positive T"),
    ("temperature", -1.0, "positive T"),
    ("temperature", float("nan"), "positive T"),
    ("temperature", float("inf"), "positive T"),
    ("temperature", True, "positive T"),
    ("temperature", "not-a-number", "positive T"),
    ("fit_split", "test", "fitted on validation"),
    ("seed", 43, "different seed"),
    ("checkpoint_sha256", "wrong", "different checkpoint"),
])
def test_rejects_invalid_temperature_record(ood_run, field, value, error):
    ood_run.temperature[field] = value
    ood_run.temperature_path.write_text(json.dumps(ood_run.temperature), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _run(ood_run)
    assert not ood_run.results.exists()


@pytest.mark.parametrize("path_attr", ["run_path", "temperature_path"])
def test_requires_run_and_temperature_files(ood_run, path_attr):
    path = getattr(ood_run, path_attr)
    path.unlink()
    with pytest.raises(FileNotFoundError, match=path.name):
        _run(ood_run)
    assert not ood_run.results.exists()


def test_missing_svhn_record_keeps_results_explicitly_unverified(ood_run, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "_plot_results", lambda *args: None)
    inventory = ood_run.run["output_inventory"]
    svhn = inventory.pop("svhn")
    ood_run.run["robustness_evaluation"] = {
        "seed": 42, "checkpoint_sha256": ood_run.run["checkpoint_sha256"],
        "clean_logits_sha256": inventory["test"].pop("npz_sha256"),
    }
    for entry in (None, {key: value for key, value in svhn.items() if key != "npz_sha256"}):
        if entry is not None:
            inventory["svhn"] = entry
        ood_run.run_path.write_text(json.dumps(ood_run.run), encoding="utf-8")
        rows = _rows(_run(ood_run))
        assert {row["ood_checkpoint_provenance"] for row in rows.values()} == {"unverified"}
        assert "SVHN checkpoint provenance is unverified" in capsys.readouterr().err


@pytest.mark.parametrize("case, error", [
    ("missing_id", "no matching cifar10"),
    ("missing_inventory", "no output inventory"),
    ("wrong_id_hash", "cifar10 NPZ SHA-256"),
    ("wrong_svhn_hash", "svhn NPZ SHA-256"),
    ("wrong_svhn_checkpoint", "no matching svhn"),
    ("wrong_checkpoint", "Checkpoint SHA-256"),
])
def test_inconsistent_provenance_is_rejected(ood_run, case, error):
    inventory = ood_run.run["output_inventory"]
    if case == "missing_id":
        del inventory["test"]
    elif case == "missing_inventory":
        del ood_run.run["output_inventory"]
    elif case == "wrong_id_hash":
        inventory["test"]["npz_sha256"] = "wrong"
    elif case == "wrong_svhn_hash":
        inventory["svhn"]["npz_sha256"] = "wrong"
    elif case == "wrong_svhn_checkpoint":
        inventory["svhn"]["checkpoint_sha256"] = "wrong"
    else:
        ood_run.checkpoint.write_bytes(b"different checkpoint")
    ood_run.run_path.write_text(json.dumps(ood_run.run), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        _run(ood_run)
    assert not ood_run.results.exists()


@pytest.mark.parametrize("dataset, count", [("id", 3), ("ood", 2)])
@pytest.mark.parametrize("field, value, error", [
    ("logits", lambda count: np.full((count, 10), np.nan, dtype=np.float32), "finite"),
    ("logits", lambda count: np.zeros((count, 9), dtype=np.float32), "float32 logits"),
    ("logits", lambda count: np.zeros((count, 10), dtype=np.float64), "float32 logits"),
    ("labels", lambda count: np.zeros((count, 1), dtype=np.int64), "int64 labels"),
    ("labels", lambda count: np.full(count, 10, dtype=np.int64), "labels in 0..9"),
    ("sample_ids", lambda count: np.arange(1, count + 1, dtype=np.int64), "sample IDs covering"),
])
def test_evaluation_rejects_bad_arrays(ood_run, dataset, count, field, value, error):
    path = getattr(ood_run, f"{dataset}_path")
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays[field] = value(count)
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match=error):
        _run(ood_run)
    assert not ood_run.results.exists()
