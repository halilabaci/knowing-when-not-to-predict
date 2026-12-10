# Model, data and mixed-stream results

## Model and data

We trained a CIFAR-adapted ResNet-18 from scratch for 50 epochs with training seeds 42, 43 and 44. All runs used the same 45,000 training and 5,000 validation examples selected with split seed 42. We used cross-entropy, SGD with momentum and a cosine learning-rate schedule. The validation checkpoint was selected by accuracy. The 10,000 official CIFAR-10 test examples were held out for evaluation.

| Seed | Selected epoch | Validation accuracy | Clean test accuracy | Clean test macro F1 | Validation temperature |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 45 | 94.56% | 93.61% | 0.9361 | 1.4718 |
| 43 | 49 | 94.30% | 93.86% | 0.9386 | 1.5192 |
| 44 | 48 | 94.32% | 93.92% | 0.9392 | 1.5155 |

The mixed stream contains 186,032 entries per model. It combines 10,000 clean CIFAR-10 images (5.38%), 150,000 CIFAR-10-C entries (80.63%) and 26,032 SVHN entries (13.99%). CIFAR-10-C contributes Gaussian noise, motion blur and fog at five severity levels. Each corruption uses the same 10,000 original test IDs. We sorted each condition by original ID, checked labels against clean CIFAR-10 and across seeds, and assigned each condition its own block of IDs before ranking the mixed stream.

CIFAR predictions count as errors if the predicted class differs from the label. Every accepted SVHN example counts as an error. We rank the pool using the shared confidence scores and break ties by condition and original ID. AURC is the mean risk across all acceptance prefixes. At 80% and 90% coverage, the prefixes contain 148,826 and 167,429 examples respectively.

## Results

The individual-model rows use three runs and report mean ± sample standard deviation. The ensemble averages probabilities from the three aligned models at T=1 and uses their maximum averaged probability for rejection ranking.

| Score | Temperature | Clean ECE ↓ | OOD AUROC ↑ | Mixed AURC ↓ | Risk@80% ↓ | Risk@90% ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSP | 1 | 0.03331 ± 0.00026 | 0.90998 ± 0.00636 | 0.15650 ± 0.00695 | 30.00% | 34.67% |
| MSP | Validation fit | 0.00909 ± 0.00160 | 0.91342 ± 0.00586 | 0.15643 ± 0.00699 | 29.81% | 34.50% |
| MaxLogit | Raw | 0.03331 ± 0.00026 | 0.90773 ± 0.00917 | 0.16732 ± 0.00650 | 29.76% | 34.52% |
| Energy | 1 | 0.03331 ± 0.00026 | 0.90737 ± 0.01027 | 0.16818 ± 0.00646 | 29.88% | 34.60% |
| Energy | Validation fit | 0.00909 ± 0.00160 | 0.90524 ± 0.01168 | 0.16968 ± 0.00650 | 30.06% | 34.67% |
| Ensemble MSP | 1 | 0.01065 | 0.91442 | 0.14348 | 28.59% | 33.20% |

Raw individual models reached 93.80% ± 0.16 percentage points in clean accuracy. The ensemble reached 94.80%. Its mixed AURC was 0.14348 compared with 0.15650 for the mean raw MSP baseline.

1. **Calibration and detection.** Validation temperature reduced mean clean ECE from 0.03331 to 0.00909. MSP AUROC increased from 0.90998 to 0.91342 and mixed AURC changed by about −0.00007. Energy AUROC decreased from 0.90737 to 0.90524 and its mixed AURC increased by about 0.00151. These measured changes are smaller than the observed variation across the three seeds.
2. **Risk–coverage on clean and corrupted images.** On seed 42, clean MSP AURC increased from 0.00744 to 0.00768 after calibration. It improved on 2 of 15 corruption conditions. Clean Energy AURC increased from 0.01181 to 0.01227 and its AURC increased on all 15 corruption conditions. [Calibration and selective results](../results/tables/aurc_seed42.csv)
3. **OOD detection and mixed rejection.** On seed 42, raw Energy had the highest CIFAR-10 versus SVHN AUROC of 0.91811. Calibrated MSP had the lowest mixed AURC of 0.15085. Across seeds, calibrated MSP had the lowest mean individual-model AURC, while raw MaxLogit had the lowest mean risk at 80% coverage. [Primary OOD results](../results/tables/ood_seed42.csv)

## Reproduction and limitations

Put the verified seed bundles and their matching temperatures under the experiment output root, with the three checkpoint files under `checkpoints/`. Use `--seed42-root` when the seed 42 bundle is stored separately.

```bash
python -m scripts.run_mixed_ensemble --seed42-root outputs/day4-handoff/seed42
```

The sample count and severity mix define this benchmark. Repeated CIFAR-10-C variants share original images, and evaluation uses one far-OOD dataset, one architecture and three training seeds. The 80% and 90% values describe ranked test-set prefixes. The results support comparisons within this setup.

- [Per-model measurements](../results/tables/mixed_seed_metrics.csv)
- [Across-seed summary](../results/tables/mixed_seed_summary.csv)
- [Mixed risk–coverage curves](../results/figures/mixed_risk_coverage.png)
