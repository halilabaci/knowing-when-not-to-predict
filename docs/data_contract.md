# Shared experiment contract

## Model and inputs

`src.models.resnet.build_model()` constructs the same CIFAR-ResNet18 for every member.
Input: RGB, 32x32, normalized using the fixed values in `src/common/datasets.py`
(also recorded in the YAML config). Keep these in sync if changing them.
Output: 10 **raw logits** in CIFAR-10 class order.
No softmax before saving logits. Use eval mode for inference.

Person 1: save the seeded 45,000 / 5,000 split indices separately; use the official
10,000 test samples only for evaluation. Wrap datasets so inference batches
contain `(image, original_dataset_label, original_dataset_index)`.

## Checkpoint

Store `checkpoints/resnet18.pth` as a dictionary with key `model_state_dict`.
Record configuration, seed, checkpoint SHA-256, chosen epoch, validation accuracy,
exact package versions and split indices in the shared run metadata.
Save best model by validation accuracy, not test accuracy.
For training resumption, store optimizer/scheduler state in a separate checkpoint.

## Outputs

All files are non-pickled NumPy NPZ:

- `logits`: float32, shape `(N, 10)`.
- `labels`: int64, shape `(N,)`, original dataset labels.
- `sample_ids`: int64, shape `(N,)`, original dataset indices, unique per file.

Paths:

```
outputs/val_logits.npz
outputs/test_logits.npz
outputs/svhn_logits.npz
outputs/corruptions/gaussian_noise_s1.npz
outputs/corruptions/motion_blur_s1.npz
outputs/corruptions/fog_s1.npz
...
```

Corruption filenames encode type and severity; each type/severity is a separate
file of 10,000 images, aligned to the original CIFAR-10 test sample IDs.
Verify label alignment for all severities. Store run metadata in a separate JSON
manifest with checkpoint hash, dataset split, corruption/severity, count and paths.
Share `temperature.json` (positive fitted T, validation split and checkpoint hash).

## Calibration

Fit T > 0 using validation NLL only. Freeze T and apply to all test conditions.
Compute top-label ECE using 15 fixed equal-width bins, NLL, and multiclass Brier
(mean over samples of the sum of squared per-class probability errors).
Report calibration before and after temperature scaling.

## OOD

CIFAR-10 test = ID; SVHN test = OOD. SVHN digit labels are not CIFAR-10 labels.
Binary OOD target: ID=0, OOD=1. Higher scores mean more likely OOD.
MSP-derived OOD score = 1 - max softmax probability.
Energy = -T * logsumexp(logits / T).
Compare T=1 with the temperature fitted on CIFAR-10 validation; never fit T on SVHN.
Report AUROC, AUPR-Out (average precision, OOD positive), and FPR95:
fraction of OOD samples incorrectly accepted when ID acceptance is at least 95%.
State class prevalence and score/threshold tie handling.

## Selective classification

Accept if maximum softmax confidence >= threshold.
Coverage = accepted / total; selective risk = errors among accepted / accepted.
Risk is undefined when no sample is accepted.
Select fixed operating thresholds from validation (e.g. 80%, 90%, 95% coverage).
Report realized test coverage and risk; also sweep scores for descriptive
risk-coverage curves on clean and corrupted test data.
AURC: mean cumulative risk across ranked acceptance prefixes;
use a documented deterministic tie convention. Lower is better.
Compare calibrated and uncalibrated scores without assuming improvement.
