"""Regression checks for the paper-specific definitions and bundled results."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import paper_v4 as m

RESULTS = Path(__file__).resolve().parents[1] / "results" / "paper_v4"


def test_ood_positive_and_ties():
    clean = np.array([.1, .5, .6, .7])
    svhn = np.array([.2] * 18 + [.5, .8])
    assert m.ood(clean, svhn)[2] == .5
    assert m.ood(np.ones(3), np.zeros(7)) == (1., 1., 0.)


def test_frozen_threshold_includes_equal_scores():
    cutoff = m.threshold(np.array([.3, .4, .2, .8]), 50)
    assert cutoff == .4
    assert m.frozen(np.array([.4, .7, .2]), np.array([True, False, True]), cutoff) == (2/3, .5)


def test_ece_top_bin_includes_one():
    p = np.array([[1., 0.], [.98, .02]])
    assert m.calibration(p, np.array([0, 1]))[2] == pytest.approx(.49)


def test_grid_and_zero_weight_prefix():
    assert len(set(m.GRID)) == 65
    assert all(sum(x) == 10 and x[2] < 10 for x in m.GRID)
    score = np.array([2., 1., 3., 4., 5.])
    errors = np.array([False, True, True, False, True])
    values = m.weighted_aurc(score, errors, [2, 2, 1], [(10, 0, 0), (4, 4, 2)])
    np.testing.assert_allclose(values, [.25, m.ranking(score, errors)[0]])


def test_cluster_preserves_all_cifar_versions():
    counts = m.draw_counts(np.random.default_rng(2026), 13, 16, 7)
    assert counts[-7:].sum() == 7
    assert counts[:13].sum() == 13
    np.testing.assert_array_equal(counts[:-7], np.tile(counts[:13], 16))


def test_fast_bootstrap_matches_explicit_resampling():
    scores = np.array([[1, 2, 2, 3], [3, 2, 1, 2], [4, 3, 2, 1], [3, 1, 4, 2]])
    errors = np.array([True, False, False, True])
    counts = np.array([2, 1, 0, 1])
    weights = (1 / np.arange(1, 5))[::-1].cumsum()[::-1] / 4
    order = np.argsort(-scores, axis=1, kind="stable")
    actual = m.paired_change(order, errors, counts, np.r_[0., weights.cumsum()])
    explicit = [m.ranking(np.repeat(s, counts), np.repeat(errors, counts))[0] for s in scores]
    np.testing.assert_allclose(actual, np.subtract(explicit[1::2], explicit[::2]), atol=1e-14)


def test_reference_grid_winners():
    rows = pd.read_csv(RESULTS / "mixtures.csv")
    table = rows.pivot(index=["seed", "clean_pct", "corrupt_pct", "svhn_pct"],
                       columns="score", values="aurc")
    assert table.shape == (195, 5)
    winners = table.idxmin(axis=1)
    assert set(winners) == {"MSP", "MSP_fitted"}
    assert (winners == "MSP_fitted").groupby(level="seed").sum().tolist() == [49, 17, 13]
    assert table.groupby(level=[1, 2, 3]).mean().idxmin(axis=1).value_counts().to_dict() == {
        "MSP": 31, "MSP_fitted": 34}


def test_reference_calibration_and_bootstrap():
    data = pd.read_csv(RESULTS / "calibration.csv").set_index(["seed", "condition", "mode"])
    metrics = data[["ece", "nll", "brier"]]
    assert len(metrics) == 96
    assert (metrics.xs("fitted", level="mode") < metrics.xs("raw", level="mode")).all().all()
    intervals = pd.read_csv(RESULTS / "bootstrap.csv")
    assert len(intervals) == 12
    mixed = intervals.query("stream == 'mixed' and score == 'MSP'").sort_values("seed")
    assert (mixed.high95 < 0).tolist() == [True, False, False]
    assert (mixed.low95 < 0).all()


def test_primary_seed_bundle_layouts(tmp_path):
    from scripts.run_paper_v4 import bundle_directory

    (tmp_path / "run.json").touch()
    assert bundle_directory(tmp_path, 42) == tmp_path
    handoff = tmp_path / "day4-handoff" / "seed42"
    handoff.mkdir(parents=True)
    (handoff / "run.json").touch()
    assert bundle_directory(tmp_path, 42) == handoff
    primary = tmp_path / "seed42"
    primary.mkdir()
    (primary / "run.json").touch()
    assert bundle_directory(tmp_path, 42) == primary
    assert bundle_directory(tmp_path, 43) == tmp_path / "seed43"


@pytest.mark.parametrize("seed", [42, 43, 44])
def test_shift_export_resolves_training_manifest(tmp_path, monkeypatch, seed):
    import json
    from src.training import export_shift_logits as export

    folder = tmp_path if seed == 42 else tmp_path / f"seed{seed}"
    folder.mkdir(exist_ok=True)
    checkpoint = tmp_path / f"resnet18_seed{seed}.pth"
    manifest = folder / "run.json"
    manifest.write_text(json.dumps({"seed": seed, "checkpoint": str(checkpoint)}), encoding="utf8")
    calls = []
    monkeypatch.setattr(export, "export_run",
                        lambda args, path, model: calls.append((args.seed, path, model)))
    assert export.main(["--seed", str(seed), "--output-root", str(tmp_path)]) == 0
    assert calls == [(seed, manifest, checkpoint)]
    assert not (tmp_path / f".seed{seed}.lock").exists()
