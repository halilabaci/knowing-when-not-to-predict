# Knowing When Not to Predict

**Confidence Calibration and Out-of-Distribution Detection in Deep Neural Networks**

CENG418 | Three-person research project | Five-day roadmap, version 2

## Project overview

An image classifier can be accurate yet confidently wrong on unfamiliar or corrupted images. We investigate calibration, OOD detection, robustness and selective classification using one CIFAR-adapted ResNet18 architecture, trained with three seeds (42, 43, 44). Seed 42 is the primary checkpoint; seeds 43/44 support mean ± standard deviation analysis and a three-model probability ensemble. The central experiment compares rejection scores in a mixed stream of clean, corrupted and OOD inputs. This is a reproducible benchmark, not a claim of production-ready safety.

| Area | Methods and outputs |
|---|---|
| Baseline | Accuracy, macro F1, confusion matrix, learning curves |
| Calibration | ECE, NLL, Brier, reliability diagram, temperature scaling |
| OOD detection | MSP, MaxLogit, Energy; AUROC, AUPR-Out, FPR95 |
| Robustness | Gaussian noise, motion blur, fog; severity 1–5 |
| Selective classification | Three scores, coverage, risk, risk-coverage curves, AURC |
| Mixed stream and repeatability | Clean + all 15 corruptions + SVHN; AURC and Risk@80/90% coverage; three seeds and probability ensemble |

### Research questions

Replicate known findings: confidence on mistakes, calibration before/after temperature scaling, OOD score comparison, and corruption severity trends. The three main questions are:

1. Does better calibration also mean better OOD detection and rejection performance?
2. How much does a validation-fitted temperature change risk-coverage on clean and corrupted data?
3. Does the strongest OOD score also provide the best rejection ranking on a mixed stream of clean, corrupted and OOD inputs?

Improvements are hypotheses, not guaranteed outcomes.

## Start here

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

## Quick start

The repository is public by team decision. Accept the owner's collaborator invitation before pushing. Keep datasets, checkpoints, raw logits, split indices, credentials and private storage links outside Git. Clone once, then switch to your assigned branch and sync main (see CONTRIBUTING.md).

```bash
git clone https://github.com/halilabaci/knowing-when-not-to-predict.git
cd knowing-when-not-to-predict
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest
```

Python 3.11/3.12 recommended. Keep a compatible PyTorch/torchvision GPU pair on Colab/Kaggle. Validate the shared runtime and pin the agreed dependency versions once; the starter requirements currently contain version ranges. CPU is adequate for metric development; confirm actual GPU timing on day 1.

## Datasets and download commands

| Dataset | Use | Source |
|---|---|---|
| CIFAR-10 | 45k train, 5k validation from official 50k; official 10k test | [Official](https://www.cs.toronto.edu/~kriz/cifar.html) |
| SVHN test | 26,032 semantic OOD samples; not CIFAR class labels | [Official](http://ufldl.stanford.edu/housenumbers/) |
| CIFAR-10-C | 3 corruptions × 5 severities × 10k = 150k images | [Zenodo](https://zenodo.org/records/2535967) |

Run from the repository root. Person 1 needs CIFAR-10 first for training, then SVHN and CIFAR-10-C for the additional seeds (can reuse a verified local/shared cache). Person 3 needs SVHN and CIFAR-10-C for the primary checkpoint. Person 2 uses logits and does not need the image datasets.

```bash
# Person 1: prepare training data first
python scripts/download_data.py --dataset cifar10
python scripts/verify_data.py --dataset cifar10
# Persons 1 and 3: additional seed / primary OOD and corruption inference
python scripts/download_data.py --dataset svhn
python scripts/download_data.py --dataset cifar10c
python scripts/verify_data.py --dataset svhn
python scripts/verify_data.py --dataset cifar10c
```

`--dataset all` is available for download and verification. `--data-root` sets an alternate data path; `--archive` supplies an existing official CIFAR-10-C.tar. CIFAR-10-C setup also prepares clean test labels for alignment, checks the official archive MD5 and extracts only the required arrays. Data, checkpoints and logits stay outside Git; see [dataset setup](docs/data_setup.md) for recovery, disk and Drive guidance. Download scripts do not train models or create train/validation indices.

## Ownership and execution order

| Person | Branch | Responsibility |
|---|---|---|
| 1 | `feature/model-training` | `src/common/` except shared scores, `src/models/`, `src/training/`, config; three seeds, clean logits, additional-seed inference, ensemble and mixed stream |
| 2 | `feature/calibration` | `src/calibration/`, `src/selective/`; temperature, clean/corruption calibration, three-score selective analysis |
| 3 | `feature/ood-robustness` | `src/ood/`, `src/robustness/`, shared `src/common/scores.py`; primary SVHN/corruption inference and OOD metrics |

1. Day 1: setup, proposal and report skeleton; Person 1 measures an epoch and trains seed 42 by evening, then seeds 43/44; others develop on synthetic data.
2. Day 2: share seed-42 checkpoint and clean logits in the morning. Person 1 exports primary SVHN logits using Person 3’s loader; Person 3 exports primary corruption logits. Person 2 fits T on validation and shares it. Coordinate SVHN ownership to avoid duplicate inference.
3. Day 3: finish primary comparisons, extra-seed logits, seed summary and ensemble; develop mixed stream analysis.
4. Day 4: integrate results, answer RQ1–RQ3 and freeze experiments in the evening. Day 5: final verification, report, slides and rehearsal.

The primary checkpoint is `checkpoints/resnet18_seed42.pth`. Additional checkpoints are `resnet18_seed43.pth` and `resnet18_seed44.pth`. Use raw logits and one `run.json` per seed. See [data contract](docs/data_contract.md).

## Repository map

`configs/`: experiment settings; `src/common/`: data, inference, NPZ and shared scores; `src/models/`, `src/training/`: model and baseline; `src/calibration/`, `src/selective/`: calibration/rejection; `src/ood/`, `src/robustness/`: OOD and corruption; `src/visualization/`: shared plots; `scripts/`: entry points; `tests/`: checks; `notebooks/`: exploration; `results/tables/`, `results/figures/`: small summaries; `reports/`: proposal, report, slides; `docs/`: handbook. `data/`, `checkpoints/`, `outputs/`: ignored local/shared artifacts.

## Minimum deliverables

- [ ] Proposal, report skeleton, seeded splits, three checkpoints and baseline results
- [ ] Clean and corruption calibration (ECE/NLL/Brier, confidence, reliability diagrams)
- [ ] Five OOD comparisons (MSP and Energy at two T settings, MaxLogit once)
- [ ] All 15 corruption conditions with accuracy and confidence trends
- [ ] Three-score selective evaluation on clean and corrupted inputs; validation thresholds and AURC
- [ ] Mixed stream risk-coverage, AURC, Risk@80/90% coverage
- [ ] Three-seed mean ± std for main metrics; probability ensemble row
- [ ] Reproducible commands, targeted tests, results and one run.json per seed
- [ ] Final report, presentation and rehearsal

Optional only after core: ViT, CIFAR-100, additional methods, demo.

**Implementation status:** the [training CLI](docs/technical_guide.md#train-and-measure-the-baseline) persists the disjoint CIFAR-10 split and supports an epoch benchmark, validation-selected weights and resumption. The [clean evaluator](docs/technical_guide.md#export-the-clean-baseline) exports logits, accuracy, macro F1, confusion counts and learning curves. The calibration, OOD/robustness, selective, ensemble and mixed-stream runners remain team tasks.

## References

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- Hendrycks & Gimpel (2017), [A Baseline for Detecting Misclassified and Out-of-Distribution Examples](https://arxiv.org/abs/1610.02136).
- Hendrycks & Dietterich (2019), [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261).
- Liu et al. (2020), [Energy-based Out-of-distribution Detection](https://arxiv.org/abs/2010.03759).
- Geifman & El-Yaniv (2017), [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500).
- Ovadia et al. (2019), [Can You Trust Your Model’s Uncertainty?](https://arxiv.org/abs/1906.02530).
- Jaeger et al. (2023), [A Call to Reflect on Evaluation Practices for Failure Detection](https://arxiv.org/abs/2211.15259).

No software license has been selected for the repository. Never commit secrets, private links or unlicensed assets.
