# Calibration Is Not Ranking: Selective Classification under Mixed Distribution Shift

CENG418 · Knowing When Not to Predict · Paper v4

We trained three CIFAR-adapted ResNet-18 models and tested whether better confidence
calibration also helps a classifier decide when to defer. The original mixed stream
contains 10,000 clean CIFAR-10 images, 150,000 corrupted images and 26,032 SVHN images.

## Paper results

| Experiment | Main finding | Data |
|---|---|---|
| Calibration | Mean clean ECE fell from 0.03331 to 0.00909. ECE, NLL and Brier score improved in all 48 labeled comparisons. | [Table I](results/paper_v4/calibration_summary.csv) |
| OOD detection | Scaled MSP had the highest single-model mean AUROC (0.9134). Raw MSP had the lowest false alarm rate (23.84%) at 95% OOD recall. | [Table II](results/paper_v4/ood_summary.csv) |
| Frozen thresholds | At 90% validation coverage, raw Energy accepted 25.98% of SVHN images and raw MSP accepted 31.10%. | [Table III](results/paper_v4/acceptance_summary.csv) |
| Error ranking | Raw or scaled MSP achieved the lowest AURC in 45 of 48 labeled comparisons. | [Table IV](results/paper_v4/ranking.csv) · [Figure 1](results/paper_v4/figures/figure-1.png) |
| Mixed stream | Mean single-model MSP AURC was 0.15650 before scaling and 0.15643 after scaling. The probability ensemble reached 0.14348. | [Table V](results/paper_v4/mixed_summary.csv) · [Ensemble](results/paper_v4/ensemble.csv) |
| Uncertainty | Only seed 42 had a paired 95% interval entirely below zero for the mixed MSP AURC change. | [Table VI](results/paper_v4/bootstrap.csv) |
| Composition | Over 65 mixtures, raw MSP won 31 times and scaled MSP 34 times on three-seed means. | [Mixtures](results/paper_v4/mixtures_summary.csv) · [Figure 2](results/paper_v4/figures/figure-2.png) |

Table II measures false alarms on clean images at 95% SVHN recall. The original
seed-42 pipeline in `src/ood` measured SVHN acceptance at 95% clean acceptance.
The [paper guide](docs/paper_v4.md) explains both conventions and how to reproduce the tables.

## Quick start

From a fresh clone or the extracted final code ZIP, create an environment and
run the tests and both plots using the included CSVs. These steps need no model
weights, datasets or GPU.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest
python -m scripts.plot_paper_v4
```

Plots go to `results/reproduction_v4/figures/`. The code distribution excludes
raw datasets, checkpoints and individual predictions. Recomputing the numerical
results requires the original saved logits or new training runs.
See the [step-by-step instructions for all three seeds](docs/paper_v4.md).

## Research questions

1. Does better calibration also mean better OOD detection and rejection performance?
2. How much does a validation-fitted temperature change risk-coverage on clean and corrupted data?
3. Does the strongest OOD score also provide the best rejection ranking on a mixed stream of clean, corrupted and OOD inputs?

## Documentation

| Need | Guide |
|---|---|
| Team assignments, daily checkpoints, proposal/report | [V2 work plan](docs/work_plan.md) |
| Python, PyTorch, GPU and model setup | [Technical guide](docs/technical_guide.md) |
| Download and verify datasets / shared storage | [Dataset setup](docs/data_setup.md) |
| Checkpoints, logits, split and run.json | [Data contract](docs/data_contract.md) |
| Measured seed 42 baseline and files for Persons 2 and 3 | [Seed 42 team handoff](docs/seed42_handoff.md) |
| Scores, temperatures, metrics, mixed stream, ensemble | [Experiment protocol](docs/experiment_protocol.md) |
| Branches, commits, PRs, review | [Contributing](CONTRIBUTING.md) |
| Migration decisions and remaining implementation | [V2 migration notes](docs/v2_migration.md) |

## Datasets and download commands

| Dataset | Use | Source |
|---|---|---|
| CIFAR-10 | 45k train, 5k validation from official 50k; official 10k test | [Official](https://www.cs.toronto.edu/~kriz/cifar.html) |
| SVHN test | 26,032 semantic OOD samples; not CIFAR class labels | [Official](http://ufldl.stanford.edu/housenumbers/) |
| CIFAR-10-C | 3 corruptions × 5 severities × 10k = 150k images | [Zenodo](https://zenodo.org/records/2535967) |

```bash
python scripts/download_data.py --dataset cifar10
python scripts/verify_data.py --dataset cifar10
python scripts/download_data.py --dataset svhn
python scripts/download_data.py --dataset cifar10c
python scripts/verify_data.py --dataset svhn
python scripts/verify_data.py --dataset cifar10c
```

`--dataset all` is available for download and verification. `--data-root` sets an alternate data path; `--archive` supplies an existing official CIFAR-10-C.tar. CIFAR-10-C setup also prepares clean test labels for alignment, checks the official archive MD5 and extracts only the required arrays. Data, checkpoints and logits stay outside Git; see [dataset setup](docs/data_setup.md) for recovery, disk and Drive guidance. Download scripts do not train models or create train/validation indices.

## Original project evaluation from saved logits

Restore the verified seed bundles from the team handoff. Each bundle needs `run.json`, `temperature.json`, validation and clean test logits, SVHN logits, and all 15 corruption files under `corruptions/`. Place the three checkpoints under `checkpoints/`. The commands below assume the seed 42 bundle is under `outputs/day4-handoff/seed42` and the other bundles are under `outputs/seed43` and `outputs/seed44`. [Artifact layout and integrity checks](docs/data_contract.md)

```bash
python -m src.ood.evaluate --id-logits outputs/day4-handoff/seed42/test_logits.npz --ood-logits outputs/day4-handoff/seed42/svhn_logits_seed42_verified.npz --run-manifest outputs/day4-handoff/seed42/run.json --temperature-json outputs/day4-handoff/seed42/temperature.json --checkpoint checkpoints/resnet18_seed42.pth --results-root outputs/verify/ood
python -m scripts.run_mixed_ensemble --seed42-root outputs/day4-handoff/seed42 --result-root outputs/verify/mixed
```

To reproduce seed 42 calibration and selective results, pass a working copy of the seed 42 bundle as `--output-root`. This runner fits and writes `temperature.json` in its input bundle. Put its result files in a separate directory.

```bash
python -m scripts.run_calibration_selective --seed 42 --output-root outputs/verify/seed42-bundle --results-root outputs/verify/calibration
```

Compare the two mixed-stream CSV files under `outputs/verify/mixed/tables/` with the committed versions. The verified run evaluates 186,032 examples per model and produces 16 per-model rows and six summary rows. Training, checkpoint selection and clean-logit export are documented in the [technical guide](docs/technical_guide.md#train-and-measure-the-baseline). For all three seeds use the [paper export instructions](docs/paper_v4.md#generate-new-bundles-from-the-public-datasets).

## Original project results

| Experiment | Reported outputs |
|---|---|
| Clean baseline | [Seed 42](results/tables/baseline_seed42.csv), [seed 43](results/tables/baseline_seed43.csv), [seed 44](results/tables/baseline_seed44.csv) |
| Calibration and selective prediction | [Calibration metrics](results/tables/calibration_seed42.csv), [validation thresholds](results/tables/selective_thresholds_seed42.csv), [risk–coverage curves](results/figures/risk_coverage_seed42.png) |
| OOD detection and corruption | [Five OOD comparisons](results/tables/ood_seed42.csv), [15 corruption conditions](results/tables/robustness_seed42.csv), [OOD ROC curves](results/figures/ood_roc_seed42.png) |
| Mixed stream and probability ensemble | [Per-model metrics](results/tables/mixed_seed_metrics.csv), [across-seed summary](results/tables/mixed_seed_summary.csv), [risk–coverage curves](results/figures/mixed_risk_coverage.png) |

The three individual runs averaged 93.80% clean accuracy with a sample standard deviation of 0.16 percentage points. At T=1 the probability ensemble reached 94.80% clean accuracy, and mixed MSP AURC decreased from 0.15650 for the mean individual baseline to 0.14348.

## References

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- Hendrycks & Gimpel (2017), [A Baseline for Detecting Misclassified and Out-of-Distribution Examples](https://arxiv.org/abs/1610.02136).
- Hendrycks & Dietterich (2019), [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261).
- Liu et al. (2020), [Energy-based Out-of-distribution Detection](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html).
- Geifman & El-Yaniv (2017), [Selective Classification for Deep Neural Networks](https://papers.nips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
- Ovadia et al. (2019), [Can You Trust Your Model’s Uncertainty?](https://arxiv.org/abs/1906.02530).
- Jaeger et al. (2023), [A Call to Reflect on Evaluation Practices for Failure Detection](https://openreview.net/forum?id=YnkGMIh0gvX).

No software license has been selected for the repository. Never commit secrets, private links or unlicensed assets.
