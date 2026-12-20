# Reproducing Calibration Is Not Ranking

This release accompanies *Calibration Is Not Ranking: Selective Classification under Mixed Distribution Shift*. All analysis commands run from the repository or extracted ZIP root. Python 3.11–3.13 is recommended.

## Check the included results

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m scripts.plot_paper_v4
```

Plotting reads the included per-seed CSVs and writes both figures under `results/reproduction_v4/figures/`. No dataset, checkpoint or network connection is needed for plotting after installation.

## Recompute from saved predictions

For a full numerical reproduction, use the original prediction bundles or regenerate them with the project's training and export commands. The repository and code archive exclude model weights, logits, raw images and private storage links. The v4 analysis reads the 54 NPZ files, three run manifests and three temperature files. It does not retrain models or modify the inputs.

```text
outputs/
  seed42/                    # also accepts day4-handoff/seed42/ or outputs/ itself
    run.json
    temperature.json
    val_logits.npz
    test_logits.npz
    svhn_logits_seed42_verified.npz   # or svhn_logits.npz for new runs
    corruptions/             # fog_s1.npz ... fog_s5.npz, likewise gaussian_noise and motion_blur
  seed43/                    # same layout, SVHN filename from run.json
  seed44/
```

```bash
python -m scripts.run_paper_v4 --outputs outputs --out results/reproduction_v4 --workers 3
python -m scripts.plot_paper_v4 --source results/reproduction_v4
python -m scripts.check_paper_v4
```

The optional accelerator `python -m pip install numba` speeds up resampling. The NumPy implementation also works without it. The reference run used NumPy 2.3.5 and Numba 0.62.1. Use the default single worker on memory-constrained systems. For a quick functional check, add `--clean-draws 10 --mixed-draws 10`. Only the default draw counts reproduce Table VI.

The manifest supplies the filename for each dataset. The loader checks available file hashes, the calibration reference, checkpoint identity, label alignment and sorted IDs. The reference inventory in `results/paper_v4/inputs.csv` records all 54 SHA-256 values. Different training runs can produce different hashes and metrics.

## Generate new bundles from the public datasets

Use a fresh checkout or extracted ZIP with empty checkpoint and output folders.
The inference and calibration commands write predictions, update run manifests and
fit fresh temperatures. Keep the original reference bundles separate. Follow
[dataset setup](data_setup.md) to obtain and verify CIFAR-10, CIFAR-10-C and SVHN.

The training, clean evaluation, shift export and calibration commands use the same
output layout. Seed 42 writes directly under its output root. For this example,
pass `outputs/seed42` explicitly for seed 42. Seeds 43 and 44 automatically append
their seed directory. Use a CUDA-enabled PyTorch build for the commands below.

```bash
python -m src.training.train --seed 42 --output-root outputs/seed42 --device cuda
python -m src.training.evaluate --seed 42 --output-root outputs/seed42 --result-root outputs/baselines --device cuda
python -m src.training.export_shift_logits --seed 42 --output-root outputs/seed42 --device cuda
python -m scripts.run_calibration_selective --seed 42 --output-root outputs/seed42 --results-root outputs/analysis

python -m src.training.train --seed 43 --device cuda
python -m src.training.evaluate --seed 43 --result-root outputs/baselines --device cuda
python -m src.training.export_shift_logits --seed 43 --device cuda
python -m scripts.run_calibration_selective --seed 43 --results-root outputs/analysis

python -m src.training.train --seed 44 --device cuda
python -m src.training.evaluate --seed 44 --result-root outputs/baselines --device cuda
python -m src.training.export_shift_logits --seed 44 --device cuda
python -m scripts.run_calibration_selective --seed 44 --results-root outputs/analysis

python -m scripts.run_paper_v4 --outputs outputs --out results/reproduction_v4
python -m scripts.plot_paper_v4 --source results/reproduction_v4
```

Use `scripts.check_paper_v4` only for the original prediction bundles. A fresh
export can change the filenames or file hashes even when the predictions agree.
For a new run, compare the summary metrics directly with the included CSV files.

## Map from paper to results/paper_v4

| Paper | Files | Interpretation |
|---|---|---|
| I | calibration.csv, validation.csv | Filter condition to test for clean accuracy, confidence, ECE, NLL and Brier. |
| II | ood.csv | OOD is positive. FPR is the fraction of clean test inputs flagged at 95% SVHN recall. AUPR-Out uses average precision. |
| III | acceptance.csv | Select MSP and Energy at T = 1. Freeze each cutoff on clean validation data and measure SVHN acceptance. |
| IV | ranking.csv | Clean and corrupted prefix risks, AURC and excess AURC. |
| V | mixed.csv, ensemble.csv | Each of the 26,032 SVHN inputs counts as an error when accepted. The ensemble averages probabilities at T = 1. |
| VI | bootstrap.csv | Observed fitted minus raw AURC and paired percentile intervals for each model. |
| Figure 1 | calibration.csv, ranking.csv | Average three corruption types at each severity within a seed, then compute the mean and sample SD. |
| Figure 2 | mixtures.csv | Five scores × 65 compositions × three seeds. Each group divides its assigned probability mass equally among its examples. |
| Fixed thresholds | frozen.csv, spearman.csv | Coverage and risk at the 90% validation target. Correlations exclude the clean point. |

Files ending in `_summary.csv` use three-seed means and sample standard deviations. Rates are fractions unless a column ends in `_pct`. Energy uses the negative of the usual energy for acceptance. Higher scores indicate greater confidence. All ties use stable order over clean test, fog, Gaussian noise, motion blur and SVHN, with ascending severity and sample ID within each group. Thresholds accept scores equal to the cutoff.

For Table VI, 1,000 clean draws resample 10,000 images. Each of 6,000 mixed draws resamples CIFAR source IDs once for all 16 versions and independently resamples the SVHN images. The same PCG64 draws apply to every model and score, with seeds 2025 and 2026 for clean and mixed data. These intervals describe sampling uncertainty for individual trained models.

The original seed-42 pipeline in `src/ood` reports the opposite FPR95 convention, the fraction of SVHN accepted at 95% clean test acceptance. Those historical outputs remain in `results/tables`. Use the v4 files above for all paper comparisons.
