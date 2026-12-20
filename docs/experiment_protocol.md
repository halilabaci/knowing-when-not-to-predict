# Experiment protocol — V2

The following protocol records the original experiments. See [the paper guide](paper_v4.md)
for the three-seed analysis, including the fixed validation thresholds, mixture grid and
paired bootstrap. In the paper, Table II reports the fraction of clean images flagged
at 95% OOD recall. The original E3 metric below reports SVHN acceptance at 95% clean acceptance.

## 1. Baseline and repeatability

One CIFAR-ResNet18 architecture, training seeds 42, 43, 44. Seed 42 is the primary model. Start from configs/resnet18.yaml: 50 epochs, batch 128, SGD LR 0.1, momentum 0.9, weight decay 0.0005, cosine annealing, cross entropy, supported GPU AMP. Measure one epoch and record deviations. Use 45k train/5k validation, separate transforms, select by validation accuracy; official test for reporting only. Save epoch loss/accuracy, accuracy, macro F1 and confusion matrix. Use raw logits, fixed evaluation transform and one run.json per seed. See data contract for split and identity.

## 2. Calibration (Person 2)

For logits z, p=softmax(z/T), T>0; fit T via mean validation NLL only. Freeze and transfer to clean and all corruption test conditions. Fit per model when comparing seeds; never fit T to OOD test. Positive T preserves argmax mathematically (check numerical ties).

- Confidence = max(p). Report overall mean confidence, confidence of correct/incorrect examples, accuracy and signed gap (mean confidence minus accuracy).
- Top-label ECE: sum over 15 fixed equal-width bins of (count/N) × abs(bin accuracy − mean confidence). Use [0,1/15], then (previous edge,next edge], include 1 and skip empty bins.
- NLL: mean negative log true-class probability (stable log-softmax/cross entropy).
- Multiclass Brier: mean over samples of sum over classes of squared probability errors (not divided by class count).
- Reliability diagram: x mean confidence, y empirical accuracy; ideal diagonal; show bin counts.

Compare T=1 and learned T on clean and 15 corruption conditions; calibration transfer is not guaranteed. Do not compute CIFAR classification metrics on SVHN digit labels.

## 3. Shared scores and OOD (Person 3)

Use `src/common/scores.py` for all experiments; all three functions return higher = more OOD:

| Method | OOD score | Selective confidence (higher = accept) | T comparison |
|---|---|---|---|
| MSP | 1 − max softmax(z/T) | 1 − OOD score | T=1 and validation T |
| MaxLogit | −max(z) | −OOD score | Raw logits, once |
| Energy | −T × logsumexp(z/T) | −OOD score | T=1 and validation T |

Raw MaxLogit is invariant to T by definition; scaling logits by positive T also leaves its sample ranking unchanged but would change score magnitude and threshold units. Keep raw MaxLogit once in OOD; if displaying both columns in selective/mixed tables, mark identical (do not claim a separate improvement). MSP sample ranking can change under multiclass temperature scaling, possibly little; test it rather than assuming. Energy can change ranking with T.

Primary ID=CIFAR-10 clean test, OOD=SVHN test. Binary target ID=0/OOD=1. Full fixed sets, report counts and positive prevalence. Five comparisons: MSP/Energy × {1, fitted T} plus MaxLogit. AUROC and average_precision_score (AUPR-Out, OOD positive); ROC and ID/OOD score histograms. FPR95 convention: sort ID OOD scores ascending; threshold = ceil(0.95*N_ID)-th order statistic; accept score <= threshold including ties. FPR95 is fraction of OOD accepted, report realized ID acceptance. This descriptive benchmark is not a deployed/test-tuned operational threshold. Perfect separation AUROC=1/FPR95=0, reversed ranking AUROC=0, constant scores AUROC=0.5/FPR95=1; AP at constant scores equals prevalence. Targeted direction and FPR95 tests.

## 4. Robustness (Persons 2/3)

Gaussian noise, motion blur, fog × severities 1–5, 10k examples each. Slice [(s−1)*10000:s*10000]; validate labels/IDs against original clean test. Evaluate seed 42 with same normalization and frozen T, no fitting/retraining on corruption. Person 3 produces accuracy and confidence vs severity (clean=0) and logits; Person 2 adds calibration metrics and selective analysis. Report all 15 conditions separately, specify any macro-average. CIFAR-10-C is labeled distribution shift, not the SVHN semantic OOD class.

## 5. Selective classification (Person 2)

Accept when confidence >= threshold. Coverage=accepted/N; rejection rate=1−coverage; selective accuracy=correct accepted/accepted; risk=incorrect accepted/accepted. If none accepted, risk undefined (null/NaN). For all three scores, choose thresholds on clean validation for target 80%, 90%, 95% coverage separately for raw and calibrated scores (MaxLogit identical). Sort confidence descending, use kth value where k=ceil(target*N); accept all ties; record realized validation coverage and threshold. Apply frozen thresholds to clean and each corrupted test condition; report realized coverage and risk.

Descriptive risk-coverage: sort by decreasing confidence; exact ties by ascending original sample ID. For each prefix k=1..N, coverage=k/N, risk=cumulative errors/k; AURC is the mean of these N risks (lower better). Prefix points within ties may not be attainable by a scalar threshold. Full coverage risk = 1−accuracy on labeled sets. Do not select deployment thresholds from test curves. Compare all three scores before/after T on clean and 15 corruption conditions. Test AURC and zero-coverage convention.

## 6. Mixed distribution (Person 1)

Use the full clean test (10,000), all 15 corruption conditions (150,000), full SVHN test (26,032), total 186,032 per seed. Clean ~5.38%, corrupted ~80.63%, OOD ~13.99%. The mixture is a fixed benchmark scenario, not an estimate of real-world prevalence. Corruptions reuse original images; do not treat variants as independent observations. Mixture weights affect AURC and risk, so report counts/proportions.

Construct a binary error indicator: clean/corrupted = predicted CIFAR class != original CIFAR label; SVHN = error for every prediction (regardless of digit label). Rejection is not counted as an accepted error. Compute confidence with shared three-score functions; use T=1 and each model's validation T for MSP/Energy; MaxLogit identical. Rank the joint pool by descending confidence with deterministic unique composite sample IDs (see contract). Compute AURC and curves; report descriptive Risk@80% and Risk@90% coverage using prefix k=ceil(target*N) and actual k/N. These metrics use test-set ranking for characterization, not threshold optimization. If also reporting operational coverage/risk, apply clean-validation thresholds unchanged and clearly label those values separately. At full coverage, risk equals total binary-error prevalence including all SVHN samples. Compare rankings with primary OOD results (RQ3).

## 7. Three seeds and ensemble (Person 1)

Keep method, temperature convention and evaluation pool fixed across seeds when reporting mean ± standard deviation for accuracy, ECE, AUROC and AURC (including mixed-stream AURC). Proposed convention: sample standard deviation (ddof=1), n=3; show each seed as well, report missing runs honestly. Fit separate positive T using each model's clean validation logits for calibrated comparisons. Never average incompatible configurations.

Probability ensemble: align examples by dataset/condition and original ID, verify labels/classes, average probabilities p_ens=(p42+p43+p44)/3. Use raw T=1 probabilities for the required ensemble baseline; if adding calibrated ensemble, average the three independently calibrated probabilities and label separately. Report ensemble accuracy, ECE, MSP-based OOD AUROC (1−max p_ens) and MSP-based selective/mixed AURC (max p_ens, ensemble argmax for labeled correctness; SVHN all errors). Compare like-for-like with raw MSP single-model rows. Ensemble is a separate row, not a fourth seed; no std across one ensemble. Do not use averaged probabilities as raw logits; MaxLogit/Energy ensemble scores are not defined by the V2 probability ensemble and are N/A unless a separate explicitly agreed definition is documented.

## 8. Required experiment matrix

| ID | Experiment | Core output | Owner |
|---|---|---|---|
| E1 | Primary baseline | Accuracy, macro F1, confusion, learning curves | 1 |
| E2 | Clean/corruption calibration, raw vs T | ECE/NLL/Brier, confidence, reliability and severity trends | 2 |
| E3 | CIFAR-10 vs SVHN | 5 comparisons, AUROC/AP/FPR95, ROC/histograms | 3 |
| E4 | 15 corruption conditions | Accuracy/confidence severity | 3 |
| E5 | Three-score selective on clean/corrupted | Validation thresholds, realized coverage/risk, curves, AURC | 2 |
| E6 | Mixed stream | Three scores, applicable T, AURC, Risk@80/90%, curves | 1 |
| E7 | Repeated seeds and ensemble | Per-seed main metrics, mean ± sample std, ensemble row | 1 |

Report CSVs with seed, checkpoint hash, dataset/condition, method, T, metric, value, count, units; add target/realized coverage and threshold where relevant. For mixed stream include composition; for ensemble identify component checkpoints. Use one run.json per seed and small sanitized summaries/figures. Keep raw numerical precision in CSV. Targeted research tests: ECE, AURC, FPR95, score direction; retain existing smoke and dataset checks. Report limitations: single architecture, three seeds, one far-OOD dataset, three corruption families, repeated original IDs, fixed mixture prevalence and GPU budget. Negative/mixed results count; no test tuning or invented results.
