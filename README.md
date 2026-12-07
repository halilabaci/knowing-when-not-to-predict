# Knowing When Not to Predict

**Confidence Calibration and Out-of-Distribution Detection in Deep Neural Networks**

CENG418 group project: a reproducible study of confidence calibration, OOD detection,
corruption robustness and selective classification using a CIFAR-adapted ResNet18.

## Research questions

1. Is the classifier overconfident, particularly on incorrect predictions?
2. Does temperature scaling improve calibration without changing top-1 accuracy?
3. How do MSP and energy compare for OOD detection?
4. How do accuracy, confidence and ECE change under image corruptions?
5. Does better calibration imply better OOD detection?
6. Can confidence-based rejection reduce selective risk?
7. Does temperature scaling change the risk-coverage trade-off?
8. How does corruption affect the risk-coverage trade-off?

## Setup

Use a shared Python environment (Python 3.11 or 3.12 recommended).
On Colab/Kaggle, keep the compatible preinstalled PyTorch/torchvision GPU pair.
Record exact package versions with `python -m pip freeze` after setup.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest
```

The requirements specify compatible version ranges, not a fully locked environment.
Freeze the actual environment on day 1 and share it with the team.
Run commands from the repository root.

## Data

| Dataset | Role | Source |
|---|---|---|
| CIFAR-10 | Training, validation, clean test | [Official](https://www.cs.toronto.edu/~kriz/cifar.html) |
| SVHN (test split) | OOD evaluation | [Official](http://ufldl.stanford.edu/housenumbers/) |
| CIFAR-10-C | Corruption evaluation | [Zenodo](https://zenodo.org/records/2535967) |

Do not commit datasets, checkpoints or large logits files. Share them separately.
Use the CIFAR-10 normalization in `src/common/datasets.py` across all datasets.

## Team ownership

| Owner | Branch | Modules |
|---|---|---|
| Person 1 | feature/model-training | `src/models`, `src/training`, `src/common` |
| Person 2 | feature/calibration | `src/calibration`, `src/selective` |
| Person 3 | feature/ood-robustness | `src/ood`, `src/robustness` |

All members contribute tests, figures, report sections and reviews.
Coordinate changes to shared files via PR.

## Experiment protocol

See [shared data contract](docs/data_contract.md) and [five-day plan](docs/work_plan.md).
The initial settings are in `configs/resnet18.yaml`. Do not tune on test datasets.
Start with a short real checkpoint on day 1, then train the final baseline.
Reuse the exact same final checkpoint for all evaluation modules.

## Current status

This is a starter repository, not a completed experiment.
Shared model construction, transforms, inference, NPZ serialization and smoke tests
are provided. Training, dataset loading, calibration, OOD, robustness and selective
classification experiment modules are TODOs assigned to the team.
No dataset has been downloaded, no model trained, and no experimental results claimed.

## References

- Guo et al. (2017), [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
- Hendrycks and Gimpel (2017), [A Baseline for Detecting Misclassified and Out-of-Distribution Examples](https://arxiv.org/abs/1610.02136).
- Hendrycks and Dietterich (2019), [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261).
- Liu et al. (2020), [Energy-based Out-of-distribution Detection](https://arxiv.org/abs/2010.03759).
- Geifman and El-Yaniv (2017), [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500).
