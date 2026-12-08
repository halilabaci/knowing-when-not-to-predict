# Seed 42 baseline and team handoff

## What is ready

Person 1 implemented dataset download and integrity checks, the reproducible CIFAR-10 split, CUDA training with resumable state, and clean evaluation with raw logits. The validation split contains 5,000 disjoint examples from the official training set. The remaining 45,000 examples were used for training. Test evaluation used the official 10,000-image test split.

The CIFAR-adapted ResNet18 ran for 50 epochs on an RTX 3050 Laptop GPU with batch size 128 and automatic mixed precision. The measured epoch durations total 47 min 43 s. Epoch 45 had the highest validation accuracy and supplied the checkpoint used for both rows.

| CIFAR-10 split | Samples | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Clean validation | 5,000 | 94.56% | 0.9453 |
| Clean test | 10,000 | 93.61% | 0.9361 |

The checkpoint SHA-256 is `99d1e25ad094a5ed276e6ccd2615f5ac6e20301bce641aa8887db7c169c4ae98`. The original run metadata records the starting commit `3e15671` with `git_dirty: true` because the pipeline was trained before it was committed. The checkpoint hash and measured results are tied to that run.

## Files to hand off from the run workspace

| File | Verified contents | Who uses it |
|---|---|---|
| `checkpoints/resnet18_seed42.pth` | Validation-selected model weights | Person 3 loads these weights for SVHN and CIFAR-10-C inference. |
| `outputs/val_logits.npz` | 5,000 clean validation examples with raw logits, labels and original IDs | Person 2 fits the positive temperature and selects acceptance thresholds here. |
| `outputs/test_logits.npz` | 10,000 clean test examples with raw logits, labels and original IDs | Person 2 evaluates frozen calibration and selective rules. Person 3 uses these clean in-distribution scores for OOD and corruption comparisons. |
| `outputs/run.json` | Seed, selected epoch, run settings, split paths and checkpoint hash shared by both NPZ files | Everyone checks that their inputs belong to this run. |
| `splits/train_indices.npy` and `splits/val_indices.npy` | 45,000 and 5,000 original CIFAR-10 training-set IDs | Person 1 reuses the split for seeds 43 and 44. Teammates can verify the validation IDs for calibration. |

Distribute the files above through the team's shared storage and retain the relative paths. Git carries the code and small [baseline table](../results/tables/baseline_seed42.csv), [learning curves](../results/figures/learning_curves_seed42.png), and [test confusion matrix](../results/figures/confusion_seed42.png).

## Next handoffs

- **Person 2** fits temperature and operating thresholds using the clean validation logits, then applies those frozen settings to clean test and, when available, corrupted logits. Return `outputs/temperature.json` with the fitted temperature, validation reference and checkpoint SHA-256. Share it and the reusable calibration and selective evaluation routines with Persons 1 and 3.
- **Person 3** uses the same seed 42 checkpoint and deterministic evaluation preprocessing for SVHN and the three CIFAR-10-C corruption types at severities 1–5. Coordinate who runs SVHN inference with Person 1 and retain one shared export. Share `outputs/svhn_logits.npz`, the 15 condition files under `outputs/corruptions/`, and the reusable loaders. Match corrupted sample IDs and labels against the clean test export and record the checkpoint association.
- **Person 1** trains and evaluates seeds 43 and 44 with the same split and settings. When the calibration and additional logits are available, report three-seed variability, the probability-averaging ensemble and mixed-stream evaluation.

The [data contract](data_contract.md) defines file names and array formats. The [technical guide](technical_guide.md#train-and-measure-the-baseline) documents training and evaluation commands.
