# Five-day roadmap — V2

Core: CIFAR-ResNet18 with seeds 42/43/44; primary seed 42; CIFAR-10, SVHN and 15 CIFAR-10-C conditions; calibration, OOD, robustness, three-score selective classification, mixed stream, seed summary and probability ensemble. ViT, CIFAR-100, extra methods and demo are optional after core.

## Person 1 — Model, data pipeline, repeated seeds and mixed stream

Branch `feature/model-training`; owns `src/common/` except the shared score module, `src/models/`, `src/training/`, `configs/`.

- Prepare official CIFAR-10, disjoint 45k/5k train/validation indices and separate transforms. Create loaders yielding original IDs. Reuse existing `build_model()`.
- Implement SGD/cross-entropy/cosine training and validation, resumable state, loss/accuracy history. Measure one epoch before estimating duration. Train seed 42 by day 1 evening, select best validation accuracy; train seeds 43/44 with the same settings overnight if feasible.
- Share the final primary checkpoint, split and clean logits day 2 morning. Compute accuracy, macro F1, confusion matrix and learning curves. Produce primary SVHN logits using Person 3’s loader (coordinate handoff).
- Produce val/test/SVHN and all 15 corruption logits for seeds 43/44 using shared inference and Person 3’s loaders. Reuse Person 2's calibration and selective functions and Person 3's scoring/metric functions. Coordinate per-seed validation fitting.
- Report main metrics (accuracy, ECE, AUROC, AURC) as mean ± std across three seeds with method/condition kept fixed. Add probability-ensemble row. Run mixed-stream evaluation for all seeds: MSP, MaxLogit and Energy; AURC, risk-coverage, Risk@80/90% coverage; raw/fitted T where applicable.
- Document commands, write model/data/mixed analysis sections. Deliver `checkpoints/resnet18_seed{42,43,44}.pth`, clean NPZ, seed-specific NPZ and run.json, split indices, figures and summaries.

Acceptance: all checkpoints load, raw logits match IDs and label alignment; seed 42 shared across main experiments. Additional seed results never overwrite primary results. If the GPU budget is insufficient, shorten the baseline transparently and report any missing runs.

## Person 2 — Calibration and selective classification

Branch `feature/calibration`; `src/calibration/`, `src/selective/`.

- Implement ECE (15 equal-width bins), stable NLL and multiclass Brier; confidence of correct/incorrect predictions; reliability diagrams. Fit positive T on clean validation NLL only; compare before/after on clean test and 15 corruption conditions with frozen T.
- Implement coverage, rejection rate, selective accuracy/risk, risk-coverage and AURC for MSP, MaxLogit and negative Energy using shared score functions. Fit separate operating thresholds at 80/90/95% validation coverage for each score/T (MaxLogit raw/fitted identical); freeze for test evaluation. Report descriptive curves independently.
- Share primary temperature.json with Person 3 and reusable calibration/selective routines with Person 1. Help verify per-seed T fitting. Deliver metric/threshold tables, reliability, severity and risk-coverage plots, ECE/AURC tests and report section.

Acceptance: T positive, argmax unchanged mathematically, risk undefined at zero coverage, full coverage risk equals 1−accuracy on labeled sets. No test tuning, no guaranteed TS benefit.

## Person 3 — OOD and robustness

Branch `feature/ood-robustness`; `src/ood/`, `src/robustness/`, shared `src/common/scores.py` (coordinate shared-file PRs with teammates).

- Prepare SVHN test and CIFAR-10-C loaders with common eval normalization and original sample IDs. Provide loader API to Person 1 early; verify labels and severity alignment.
- Maintain shared `msp`, `maxlogit`, `energy` (all higher = OOD); implement AUROC/AP/FPR95 and test direction/ties. Primary OOD: five comparisons, MSP/Energy at T=1 and validation T, MaxLogit once. Use primary SVHN logits from Person 1 or generate once if agreed; never tune T using OOD test data.
- Export seed-42 corruption logits for all 15 conditions, share by corruption type with Person 2. Report accuracy/confidence vs severity (clean severity 0), ROC, score histograms, five-way table and report section. Share score functions and loader with Person 1 for additional-seed inference.

Acceptance: hashes/IDs correct, five OOD comparisons and 15 conditions, correct score orientation and FPR95 convention. Corruption remains labeled distribution shift; mixed stream is a separate analysis owned by Person 1.

## Schedule and daily gates

| Day | Person 1 | Person 2 | Person 3 | Joint gate |
|---|---|---|---|---|
| 1 | Split, loader, epoch timing, train seed 42; seed 43/44 overnight | ECE/NLL/Brier and coverage on synthetic logits; report skeleton | SVHN/CIFAR-10-C loaders, score functions | Environment, contracts, proposal, report skeleton; seed 42 trained by evening |
| 2 | Share primary checkpoint and clean/SVHN logits; baseline figures | Fit T, clean calibration and selective analysis | OOD metrics; primary 15 corruption logits | Hash/ID check; real logits; extra seed training complete |
| 3 | Extra seed logits, seed summary, ensemble and mixed pipeline | Corruption calibration, clean/corrupted AURC | Five OOD comparisons, robustness curves | All logits shared, first real result tables |
| 4 | Mixed stream results, model/data/mixed report | Calibration/selective report and figures | OOD/robustness report and figures | Integrate tables, discuss RQ1–3, freeze experiments evening |
| 5 | Joint code review, reproducible commands, report, slides, rehearsal | Joint | Joint | Verified final deliverables |

Work in parallel. On day 1 synthetic inputs are permitted but never reported as final results. Day 1 write proposal together and submit if required; open report skeleton and fill sections as results arrive. Small daily PRs; module owner may merge own PR, shared changes need a teammate review. If timing fails, measure actual budget, resume or shorten training and explicitly log deviations; do not invent results. No new experiments after day 4 freeze unless team explicitly changes plan.

Data setup: Person 1 downloads CIFAR-10 first, then prepares/copies verified SVHN and CIFAR-10-C for seeds 43/44. Person 3 downloads SVHN/CIFAR-10-C (clean test labels also prepared). Person 2 needs no raw images. See [data setup](data_setup.md).

Final report: known findings replication, RQ1–RQ3, datasets/splits, architecture, methods and definitions, experiment matrix, measured tables/figures, three-seed variability and ensemble, mixed composition, limitations, reproducibility and contributions. Each member presents own module; proposal, report, slides and rehearsal are core deliverables.
