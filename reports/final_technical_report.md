# Knowing When Not to Predict

**Confidence calibration, distribution shift and selective classification**

CENG418 · Halil Abacı, Barış Eren Şahin and Hilal Ay

## Abstract

A classifier can achieve high test accuracy and still assign high confidence to errors under distribution shift. We trained three CIFAR-adapted ResNet-18 models and evaluated temperature scaling, out-of-distribution (OOD) detection and selective classification on clean CIFAR-10, 15 CIFAR-10-C conditions and SVHN. Mean clean accuracy was **93.80% ± 0.16 percentage points** across seeds. Validation-fitted temperature scaling lowered mean clean expected calibration error (ECE) from **0.03331 to 0.00909**, while mean mixed-stream MSP AURC changed from **0.15650 to 0.15643**. Raw Energy achieved the highest seed 42 OOD AUROC (**0.91811**). The three-model probability ensemble achieved **94.80%** clean accuracy and the lowest observed mixed AURC (**0.14348**). These results distinguish probability calibration, OOD separation and error ranking as separate evaluation objectives.

## 1. Introduction

A model's confidence can guide a decision to accept or defer a prediction. That decision becomes harder when accepted inputs include familiar images, corrupted versions of familiar images and images from a different task. We use clean CIFAR-10 as the in-distribution reference, CIFAR-10-C as labeled shift and SVHN as semantic OOD. Evaluating the same scores across these settings lets us ask three questions.

1. **RQ1.** Does better calibration also improve OOD detection and rejection?
2. **RQ2.** How much does validation-fitted temperature scaling change risk–coverage on clean and corrupted data?
3. **RQ3.** Does the strongest OOD score also rank errors best in a mixed stream of clean, corrupted and OOD inputs?

## 2. Related work

Guo et al. showed that modern neural classifiers can be miscalibrated and evaluated temperature scaling as a simple post-processing method. Ovadia et al. found that uncertainty estimates degrade under dataset shift and that post-hoc calibration has limited transfer. We fit one temperature on clean validation data per model and measure its transfer at each corruption severity. [Guo et al. (2017)](https://proceedings.mlr.press/v70/guo17a.html) · [Ovadia et al. (2019)](https://arxiv.org/abs/1906.02530)

Hendrycks and Gimpel introduced maximum softmax probability (MSP) as a baseline for misclassification and OOD detection. Liu et al. proposed Energy as an OOD score. Hendrycks and Dietterich established standardized evaluation under common corruptions. We compare the two scores and raw MaxLogit, using the same checkpoint and evaluation sets for each primary comparison. [Hendrycks and Gimpel (2017)](https://arxiv.org/abs/1610.02136) · [Liu et al. (2020)](https://arxiv.org/abs/2010.03759) · [Hendrycks and Dietterich (2019)](https://arxiv.org/abs/1903.12261)

Geifman and El-Yaniv frame selective classification as a trade-off between coverage and risk. Jaeger et al. argue that failure detection should be evaluated across multiple sources of error. We report both risk–coverage rankings and frozen operating thresholds, and study a mixed pool that combines classification errors with accepted OOD inputs. [Geifman and El-Yaniv (2017)](https://arxiv.org/abs/1705.08500) · [Jaeger et al. (2023)](https://arxiv.org/abs/2211.15259)

## 3. Data and model

| Dataset | Role | Examples |
| --- | --- | ---: |
| CIFAR-10 training set | Model fitting and clean validation | 45,000 train + 5,000 validation |
| CIFAR-10 test set | Clean evaluation and ID reference | 10,000 |
| CIFAR-10-C | Gaussian noise, motion blur and fog at severities 1–5 | 15 × 10,000 |
| SVHN test set | Semantic OOD | 26,032 |

Split seed 42 defined the same disjoint 45,000/5,000 split for training seeds 42, 43 and 44. All checkpoints were selected by clean validation accuracy. We held out the official CIFAR-10 test set for evaluation. Original IDs align each corruption with the corresponding clean test images and align the three models for ensembling. Each corruption condition contributes a distinct block of IDs to the mixed ranking. [Data contract](../docs/data_contract.md)

The CIFAR-adapted ResNet-18 uses a 3 × 3 stride-1 input convolution, an identity layer in place of the initial max-pool and a ten-class output. The models were trained from scratch for 50 epochs with batch size 128, cross-entropy, SGD with momentum 0.9, initial learning rate 0.1 and weight decay 0.0005. A cosine scheduler controlled the learning rate, and training on the GPU used automatic mixed precision. Training used random augmentation, and evaluation used deterministic transforms with shared normalization. [Model implementation](../src/models/resnet.py) · [Training configuration](../configs/resnet18.yaml)

## 4. Methods and experiment matrix

We compute probabilities as $p_T=\operatorname{softmax}(z/T)$ for logits $z$. We choose $T$ by minimizing mean negative log-likelihood (NLL) over $T\in[0.05,20]$ on that model's 5,000 clean validation examples and freeze it for evaluation. Positive temperature scaling preserves the predicted class. Top-label ECE uses 15 equal-width bins and weights each bin's absolute confidence–accuracy gap by its sample fraction. The multiclass Brier score averages the sum of squared probability errors across the ten classes.

| Method | OOD score, higher means more OOD | Selective confidence, higher means accept | Temperature |
| --- | --- | --- | --- |
| MSP | $1-\max p_T$ | $\max p_T$ | $T=1$ and fitted $T$ |
| MaxLogit | $-\max z$ | $\max z$ | Raw logits |
| Energy | $-T\log\sum_j \exp(z_j/T)$ | $T\log\sum_j \exp(z_j/T)$ | $T=1$ and fitted $T$ |

The OOD benchmark uses SVHN as the positive class. AUROC summarizes separation across thresholds, and AUPR-Out uses average precision. We define FPR95 as the fraction of SVHN accepted as ID at the cutoff chosen to accept 95% of clean CIFAR-10, including ties. This convention sets the operating point by ID acceptance.

For selective classification, coverage is the fraction accepted and risk is the error rate among accepted examples. We choose thresholds for 80%, 90% and 95% target coverage on clean validation, accepting ties, and freeze them for test evaluation. We also report descriptive risk–coverage curves from ranked test prefixes. AURC is the mean risk over all nonempty prefixes, and E-AURC subtracts the oracle AURC obtained by ranking errors last. Risk@80% and Risk@90% on a ranked test pool use the corresponding prefix sizes.

The mixed stream has 186,032 examples per model, comprising 10,000 clean (5.38%), 150,000 corrupted (80.63%) and 26,032 SVHN (13.99%). A CIFAR prediction is an error when its class is incorrect. Every accepted SVHN example counts as an error. The three-model ensemble averages aligned $T=1$ probabilities, uses their argmax for CIFAR predictions and ranks by the maximum averaged probability. Individual-model summaries use the sample standard deviation over three seeds.

| ID | Experiment | Scope | Outputs |
| --- | --- | --- | --- |
| E1 | Baseline | Clean CIFAR-10, seeds 42–44 | Accuracy, macro F1, confusion matrices and learning curves |
| E2 | Calibration | Seed 42, clean + 15 corruptions, raw and fitted $T$ | ECE, NLL, Brier, confidence and reliability |
| E3 | OOD detection | Seed 42, clean CIFAR-10 vs SVHN, five score settings | AUROC, AUPR-Out, FPR95 and ROC |
| E4 | Corruption robustness | Seed 42, three families × five severities | Accuracy and mean confidence |
| E5 | Selective classification | Seed 42, clean + 15 corruptions, three scores | Frozen thresholds, coverage, risk and AURC |
| E6 | Mixed-stream ranking | Seeds 42–44, 186,032 examples per model | AURC, Risk@80%, Risk@90% and risk–coverage |
| E7 | Variability and ensemble | Three matched runs and one raw probability ensemble | Mean ± sample SD and ensemble metrics |

[Experiment protocol](../docs/experiment_protocol.md)

## 5. Results

### 5.1 Clean baseline

| Seed | Selected epoch | Validation accuracy | Test accuracy | Test macro F1 | Fitted $T$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 45 | 94.56% | 93.61% | 0.9361 | 1.4718 |
| 43 | 49 | 94.30% | 93.86% | 0.9386 | 1.5192 |
| 44 | 48 | 94.32% | 93.92% | 0.9392 | 1.5155 |

The three-seed mean test accuracy was 93.80%, with a sample standard deviation of 0.16 percentage points. [Seed 42](../results/tables/baseline_seed42.csv) · [Seed 43](../results/tables/baseline_seed43.csv) · [Seed 44](../results/tables/baseline_seed44.csv)

For seed 42, validation loss reached its plateau near the selected epoch while training accuracy approached 100%. The learning curves for seeds 43 and 44 follow the same pattern. [Seed 43 curves](../results/figures/learning_curves_seed43.png) · [Seed 44 curves](../results/figures/learning_curves_seed44.png) · [Seed 42 confusion matrix](../results/figures/confusion_seed42.png)

![Seed 42 training and validation curves](../results/figures/learning_curves_seed42.png)

### 5.2 Calibration and corruption robustness

For seed 42, fitting $T=1.4718$ reduced validation NLL from 0.2025 to 0.1763. On clean test, ECE fell from 0.0333 to 0.0099, NLL from 0.2309 to 0.1983 and Brier score from 0.0985 to 0.0936. Mean confidence on errors fell from 77.64% to 69.14%. Test accuracy stayed at 93.61%.

![Seed 42 reliability diagrams](../results/figures/reliability_seed42.png)

| Seed 42 condition | Severity | Accuracy | Raw mean confidence | ECE at $T=1$ | ECE at fitted $T$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean | 0 | 93.61% | 96.93% | 0.0333 | 0.0099 |
| Fog | 5 | 72.13% | 89.33% | 0.1720 | 0.1111 |
| Motion blur | 5 | 62.65% | 88.11% | 0.2547 | 0.1899 |
| Gaussian noise | 5 | 26.65% | 82.88% | 0.5623 | 0.4779 |

ECE, NLL and Brier improved on all 16 seed 42 conditions. Under severity-5 Gaussian noise, mean confidence after scaling was still 74.44% at 26.65% accuracy. Across the three corruption families, accuracy fell faster than confidence as severity increased. [Calibration measurements](../results/tables/calibration_seed42.csv) · [All corruption measurements](../results/tables/robustness_seed42.csv) · [Confidence by severity](../results/figures/confidence_severity_seed42.png)

![Seed 42 accuracy by corruption severity](../results/figures/accuracy_severity_seed42.png)

![Seed 42 calibration by corruption severity](../results/figures/ece_severity_seed42.png)

### 5.3 Out-of-distribution detection

| Seed 42 score | Temperature | AUROC ↑ | AUPR-Out ↑ | FPR95 ↓ |
| --- | --- | ---: | ---: | ---: |
| MSP | 1 | 0.90701 | 0.94558 | 62.20% |
| MSP | Validation fit | 0.91228 | 0.95109 | 57.55% |
| MaxLogit | Raw | 0.91692 | 0.95942 | 42.82% |
| Energy | 1 | **0.91811** | 0.96073 | 40.93% |
| Energy | Validation fit | 0.91783 | **0.96084** | **40.85%** |

Raw Energy led on AUROC. Fitted Energy led on AUPR-Out and FPR95, and still accepted 40.85% of SVHN at 95% clean acceptance. Fitting $T$ lowered MSP FPR95 by 4.64 percentage points. [OOD measurements](../results/tables/ood_seed42.csv) · [Score distributions](../results/figures/ood_score_distributions_seed42.png)

![Seed 42 CIFAR-10 versus SVHN ROC curves](../results/figures/ood_roc_seed42.png)

### 5.4 Selective prediction on labeled data

| Seed 42 clean score | Temperature | AURC ↓ | E-AURC ↓ | Risk@80% ↓ | Risk@90% ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| MSP | 1 | **0.00744** | **0.00535** | **0.99%** | **2.33%** |
| MSP | Validation fit | 0.00768 | 0.00559 | 1.01% | 2.36% |
| MaxLogit | Raw | 0.01143 | 0.00934 | 1.73% | 2.83% |
| Energy | 1 | 0.01181 | 0.00972 | 1.80% | 2.99% |
| Energy | Validation fit | 0.01227 | 0.01018 | 1.90% | 3.14% |

MSP had the lowest AURC on all 16 labeled conditions, with $T=1$ on 14 conditions and fitted $T$ on two. Fitting $T$ increased Energy AURC on all 16. For the frozen raw-MSP threshold targeting 90% validation coverage, clean test coverage was 89.2% with 2.15% risk. Under severity-5 Gaussian noise, realized coverage fell to 41.2% and accepted risk rose to 64.2%. These operational figures use the fixed validation threshold. The table above uses ranked test prefixes. [Risk–coverage measurements](../results/tables/aurc_seed42.csv) · [Thresholds](../results/tables/selective_thresholds_seed42.csv) · [Frozen-threshold measurements](../results/tables/selective_seed42.csv)

![Risk–coverage on clean data and severity-5 Gaussian noise](../results/figures/risk_coverage_seed42.png)

### 5.5 Mixed stream and ensemble

The five individual-model settings below are three-seed means. Standard deviations are shown for clean ECE, OOD AUROC and mixed AURC. The ensemble is a single evaluation.

| Score | Temperature | Clean ECE ↓ | OOD AUROC ↑ | Mixed AURC ↓ | Risk@80% ↓ | Risk@90% ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| MSP | 1 | 0.03331 ± 0.00026 | 0.90998 ± 0.00636 | 0.15650 ± 0.00695 | 30.00% | 34.67% |
| MSP | Validation fit | 0.00909 ± 0.00159 | 0.91342 ± 0.00586 | 0.15643 ± 0.00699 | 29.81% | 34.50% |
| MaxLogit | Raw | 0.03331 ± 0.00026 | 0.90773 ± 0.00917 | 0.16732 ± 0.00650 | 29.76% | 34.52% |
| Energy | 1 | 0.03331 ± 0.00026 | 0.90737 ± 0.01027 | 0.16818 ± 0.00646 | 29.88% | 34.60% |
| Energy | Validation fit | 0.00909 ± 0.00159 | 0.90524 ± 0.01168 | 0.16968 ± 0.00650 | 30.06% | 34.67% |
| Ensemble MSP | 1 | 0.01065 | 0.91442 | **0.14348** | **28.59%** | **33.20%** |

The ensemble improved clean accuracy from the three-seed mean of 93.80% to 94.80% and reduced mixed AURC from the raw-MSP mean of 0.15650 to 0.14348. The 80% and 90% prefixes contain 148,826 and 167,429 examples per model. [Per-model measurements](../results/tables/mixed_seed_metrics.csv) · [Across-seed summary](../results/tables/mixed_seed_summary.csv)

![Mixed risk–coverage curves for individual models and the probability ensemble](../results/figures/mixed_risk_coverage.png)

## 6. Discussion

### RQ1. Does better calibration improve OOD detection and rejection?

**The effect depends on the score and the evaluation objective.** Temperature scaling lowered mean clean ECE from 0.03331 to 0.00909 and improved seed 42 ECE, NLL and Brier on every labeled condition. OOD AUROC moved in different directions across scores. Across seeds, MSP rose from 0.90998 to 0.91342, while Energy fell from 0.90737 to 0.90524. Mixed MSP AURC changed by about −0.00007 and mixed Energy AURC rose by about 0.00151. Calibration changes the probability values, while rejection depends on the order of examples. The measured ECE improvement therefore provides evidence about probability quality. OOD and rejection need their own measurements.

### RQ2. How much does validation temperature change risk–coverage?

**The observed changes were small, with limited improvement from scaling.** On seed 42 clean test, MSP AURC rose from 0.00744 to 0.00768 and Energy AURC rose from 0.01181 to 0.01227. Fitted MSP improved AURC in only two of 15 corruption conditions. The differences due to scaling were small relative to the observed three-seed spread in mixed-stream AURC. Fixed thresholds also became unreliable under severe corruption. At the raw-MSP threshold targeting 90% coverage, severity-5 Gaussian noise produced 41.2% coverage and 64.2% risk. A ranked test prefix and a frozen validation threshold answer different questions and should be reported separately.

### RQ3. Does the best OOD score also rank mixed-stream errors best?

**The leading method depends on what counts as a failure.** Raw Energy led the primary seed 42 CIFAR-10 versus SVHN comparison with AUROC 0.91811. MSP led AURC on all 16 seed 42 labeled conditions. In the mixed stream, calibrated MSP had the lowest mean individual-model AURC (0.15643), while raw MaxLogit had the lowest mean individual-model Risk@80% (29.76%). The probability ensemble with raw MSP had the lowest mixed AURC overall (0.14348). OOD AUROC rewards separation of SVHN from clean CIFAR-10. Mixed AURC also depends on how the score orders classification errors within clean and corrupted CIFAR images.

### Findings reproduced from prior work

Raw confidence remained high on errors, and validation temperature scaling improved clean calibration, consistent with the settings studied by Guo et al. and Hendrycks and Gimpel. Increasing corruption severity reduced accuracy and left a substantial confidence gap, consistent with corruption benchmarks and the limited transfer of in-distribution calibration discussed by Hendrycks and Dietterich and Ovadia et al. Energy improved the primary OOD comparison over MSP, consistent with Liu et al. The difference between the OOD leader and the rejection leader illustrates the value of evaluating several failure sources together, as argued by Jaeger et al. These are qualitative replications within the present benchmark. [Calibration](https://proceedings.mlr.press/v70/guo17a.html) · [MSP](https://arxiv.org/abs/1610.02136) · [Corruptions](https://arxiv.org/abs/1903.12261) · [Dataset shift](https://arxiv.org/abs/1906.02530) · [Energy](https://arxiv.org/abs/2010.03759) · [Failure detection](https://arxiv.org/abs/2211.15259)

### Limitations

The benchmark uses one architecture, three training seeds, one fixed train/validation split, three corruption families and one far-OOD dataset. Detailed corruption, calibration and frozen-threshold comparisons use seed 42. The three-seed standard deviations describe variation across the measured runs. The mixed pool deliberately contains 80.63% corrupted CIFAR entries, and corruption variants reuse original images. A different mixture could change the ranking of methods. ECE depends on the binning scheme, and this study uses one post-hoc calibration method and one probability ensemble. The test-prefix risk figures characterize this benchmark's ranking and provide no operational risk guarantee.

## 7. Reproducibility

Use the team handoff's three checkpoints and verified seed bundles, including each run manifest, validation temperature, clean logits, SVHN logits and the 15 corruption files. Match checkpoint and artifact SHA-256 values and keep the original sample IDs. Run the commands from the repository root. Make a working copy of the seed 42 bundle for calibration because that runner writes its fitted temperature into the bundle. The README gives the exact OOD, calibration and mixed-stream commands and the expected output paths. The mixed evaluation produces 16 per-model rows (including the ensemble) and six summary rows. [Reproduction commands](../README.md#reproduce-evaluation-from-saved-logits) · [Data setup](../docs/data_setup.md)

## 8. Contributions

| Team member | Contributions |
| --- | --- |
| Halil Abacı | CIFAR-10 pipeline and reproducible split, CIFAR-adapted ResNet-18 training and clean evaluation for seeds 42–44, additional-seed shift-logit exports, mixed-stream evaluation, probability ensemble and model/data/mixed results. |
| Barış Eren Şahin | Temperature scaling, calibration metrics and plots, selective-classification and risk–coverage analyses, frozen validation thresholds, calibration and selective tests, and the corresponding report section. |
| Hilal Ay | Shared OOD scoring, SVHN and CIFAR-10-C loaders, primary SVHN and corruption evaluations, OOD and robustness tables and figures, and the corresponding report analysis. |

[Team work plan](../docs/work_plan.md) · [Model, OOD and mixed results](https://github.com/halilabaci/knowing-when-not-to-predict/blob/66371a5b3da750d3196ebc3d7599b2171db70f26/reports/day4_model_data_mixed.md) · [Calibration and selective results](https://github.com/halilabaci/knowing-when-not-to-predict/blob/66371a5b3da750d3196ebc3d7599b2171db70f26/reports/day4_calibration_selective.md)

## References

1. Guo et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html).
2. Hendrycks and Gimpel (2017). [A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks](https://arxiv.org/abs/1610.02136).
3. Hendrycks and Dietterich (2019). [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261).
4. Liu et al. (2020). [Energy-based Out-of-distribution Detection](https://arxiv.org/abs/2010.03759).
5. Geifman and El-Yaniv (2017). [Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500).
6. Ovadia et al. (2019). [Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift](https://arxiv.org/abs/1906.02530).
7. Jaeger et al. (2023). [A Call to Reflect on Evaluation Practices for Failure Detection in Image Classification](https://arxiv.org/abs/2211.15259).
