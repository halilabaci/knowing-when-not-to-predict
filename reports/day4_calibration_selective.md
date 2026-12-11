# Calibration and selective classification results

All results in this section use the primary seed 42 checkpoint (`99d1e25a…`). The temperature was fitted once on the clean CIFAR-10 validation split and then frozen for the clean test set and all 15 CIFAR-10-C conditions. No test, corruption or SVHN data was used to fit the temperature or the operating thresholds.

## Definitions

- **ECE:** top-label expected calibration error with 15 equal-width bins `[0, 1/15], (1/15, 2/15], …, (14/15, 1]`, weighted by bin size. Empty bins are skipped.
- **NLL** is the mean negative log-likelihood of the true class. **Brier** is the multiclass Brier score summed over the 10 classes and averaged over examples.
- **Temperature scaling:** a single positive T minimises the mean validation NLL of `softmax(z / T)`. T is optimised in log space over [0.05, 20]. Because T > 0, it never changes the predicted class, and the runner checks this on every condition.
- **Selective prediction:** the model accepts an example when its confidence is at least a threshold. Confidence is the negated shared OOD score: MSP `max softmax(z/T)`, MaxLogit `max z` and Energy `T · logsumexp(z/T)`. MaxLogit does not depend on T and is reported once.
- **Operating thresholds:** for each score/temperature pair and a target coverage of 80%, 90% or 95%, the threshold is the k-th largest validation confidence with `k = ceil(target · N)`. Ties are accepted. The thresholds are then frozen for every test condition. Risk is the error rate among accepted examples and is undefined (NaN) at zero coverage.
- **Risk–coverage:** examples are sorted by decreasing confidence, with ties broken by ascending sample ID. AURC is the mean of all prefix risks. E-AURC subtracts the AURC of an oracle that ranks every error last.

## Temperature scaling on clean data

The fitted temperature is **T = 1.4718** (validation NLL 0.2025 → 0.1763). A temperature above 1 means the raw model is overconfident.

| Split | Temperature | Accuracy | Mean confidence | Confidence on errors | ECE ↓ | NLL ↓ | Brier ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 1 | 94.56% | 97.38% | 79.69% | 0.0282 | 0.2025 | 0.0866 |
| Validation | 1.4718 | 94.56% | 95.05% | 71.01% | 0.0073 | 0.1763 | 0.0826 |
| Test | 1 | 93.61% | 96.93% | 77.64% | 0.0333 | 0.2309 | 0.0985 |
| Test | 1.4718 | 93.61% | 94.58% | 69.14% | **0.0099** | **0.1983** | **0.0936** |

On the clean test set, temperature scaling cut ECE by about 70% and also improved NLL and Brier, without changing accuracy. The raw model still assigns 77.6% mean confidence to its wrong predictions. After scaling this drops to 69.1%, so misclassified images remain confidently predicted. The other two seeds give similar temperatures (1.5192 and 1.5155), and mean clean ECE across the three seeds falls from 0.0333 to 0.0091 (see the model and mixed-stream section).

![Reliability diagrams before and after temperature scaling](../results/figures/reliability_seed42.png)

## Calibration under corruption

The temperature fitted on clean validation data improved ECE, NLL and Brier on **all 16** clean and corrupted conditions. However, the improvement shrinks relative to the remaining error as severity increases:

| Condition | Severity | Accuracy | ECE (T = 1) | ECE (T = 1.4718) | NLL (T = 1) | NLL (T = 1.4718) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clean | 0 | 93.61% | 0.0333 | 0.0099 | 0.231 | 0.198 |
| Fog | 5 | 72.13% | 0.1720 | 0.1111 | 1.196 | 0.941 |
| Motion blur | 5 | 62.65% | 0.2547 | 0.1899 | 1.763 | 1.336 |
| Gaussian noise | 5 | 26.65% | 0.5623 | 0.4779 | 4.905 | 3.521 |

Under Gaussian noise at severity 5, the calibrated model is still 74.4% confident on average while being correct on only 26.7% of images. A single temperature learned on clean data rescales all confidences by the same factor, so it cannot follow an accuracy drop that depends on the type and severity of the shift. This agrees with the known finding that post-hoc calibration on in-distribution data does not transfer to dataset shift (Ovadia et al., 2019).

![ECE, confidence gap and NLL by corruption severity](../results/figures/ece_severity_seed42.png)

## Risk–coverage on clean and corrupted data

| Score | Temperature | AURC ↓ | E-AURC ↓ | Risk at 80% ↓ | Risk at 90% ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| MSP | 1 | **0.00744** | **0.00535** | **0.99%** | **2.33%** |
| MSP | 1.4718 | 0.00768 | 0.00559 | 1.01% | 2.36% |
| MaxLogit | Raw | 0.01143 | 0.00934 | 1.73% | 2.83% |
| Energy | 1 | 0.01181 | 0.00972 | 1.80% | 2.99% |
| Energy | 1.4718 | 0.01227 | 0.01018 | 1.90% | 3.14% |

Clean test set, seed 42. Full-coverage risk is 6.39% (1 − accuracy) for every score. Risk at 80% and 90% uses the ranked test prefixes.

- **MSP is the best ranking for rejecting misclassified in-distribution images.** It has the lowest AURC on all 16 conditions: raw MSP on 14 and calibrated MSP on 2. Raw MSP beats MaxLogit on all 16. On clean data, MaxLogit and Energy have 1.7 to 1.9 times the excess AURC of MSP. This is the opposite of the OOD ranking, where Energy and MaxLogit beat MSP for CIFAR-10 versus SVHN detection.
- **Better calibration did not mean better rejection.** Temperature scaling lowered ECE everywhere, yet calibrated MSP had a lower AURC on only 2 of 15 corruption conditions and a higher AURC on clean data. Calibrated Energy had a higher AURC on clean data and on all 15 corruptions. ECE measures whether the confidence values match accuracy. AURC measures only how examples are ordered, and a single temperature changes that order very little.

![Risk–coverage curves on clean test and Gaussian noise severity 5](../results/figures/risk_coverage_seed42.png)

## Frozen operating thresholds under shift

Thresholds chosen on clean validation data hit their targets on the clean test set (MSP at T = 1: 79.1%, 89.2% and 93.8% coverage, with risks of 0.95%, 2.15% and 3.36%). They do not hold under corruption:

| Condition (severity 5) | Target coverage | Realised coverage (MSP, T = 1) | Risk among accepted |
| --- | ---: | ---: | ---: |
| Fog | 90% | 64.2% | 13.2% |
| Motion blur | 90% | 59.1% | 22.7% |
| Gaussian noise | 90% | 41.2% | 64.2% |
| Gaussian noise | 80% | 18.1% | 51.5% |

Under shift, the frozen threshold rejects more examples, because confidence drops, but the accepted examples are still much riskier than on clean data. With Gaussian noise at severity 5, over half of the accepted images are wrong even when only 18% are accepted. A threshold chosen for a clean-data risk level therefore cannot be relied on to keep that risk level under distribution shift. Temperature scaling changes these numbers by at most about one percentage point.

## Answers to the research questions (calibration view)

- **RQ1. Does better calibration mean better OOD detection and rejection?** Not reliably. Temperature scaling clearly improved ECE, NLL and Brier, and it helped MSP OOD detection. It did not improve the rejection ranking on clean or corrupted data, and it made Energy slightly worse.
- **RQ2. How much does validation temperature change risk–coverage?** Very little. The clean MSP AURC changed from 0.00744 to 0.00768, and the changes under corruption are of the same size. These changes are small compared with the variation across seeds reported for the mixed stream.
- **RQ3 (labelled data only).** The best OOD score (Energy) was not the best score for rejecting misclassified images. MSP ranked errors better on every labelled condition.

## Reproduction and limitations

```bash
python -m scripts.run_calibration_selective --seed 42
```

The script reads `outputs/val_logits.npz`, `outputs/test_logits.npz` and `outputs/corruptions/*.npz`. It writes `outputs/temperature.json`, five tables in `results/tables/` and three figures in `results/figures/`. It checks sample IDs, labels and the checkpoint hash, and verifies that temperature scaling does not change any prediction.

Limitations:

- The per-condition calibration and selective analysis uses only seed 42. The three-seed results cover clean ECE and the mixed stream.
- Temperature scaling is the only calibration method evaluated.
- ECE depends on the binning scheme and is reported with 15 equal-width bins only.
- The 80/90/95% thresholds describe one validation split of 5,000 images.

Tables:

- [Calibration metrics](../results/tables/calibration_seed42.csv)
- [Validation thresholds](../results/tables/selective_thresholds_seed42.csv)
- [Selective results with frozen thresholds](../results/tables/selective_seed42.csv)
- [AURC and E-AURC](../results/tables/aurc_seed42.csv)
- [Temperature record](../results/tables/temperature_seed42.json)
