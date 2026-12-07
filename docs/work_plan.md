# Five-day work plan

| Day | Person 1 | Person 2 | Person 3 |
|---|---|---|---|
| 1 | Data split, shared API, short checkpoint | ECE/NLL/Brier and coverage tests | SVHN/CIFAR-10-C loader, MSP |
| 2 | Main ResNet18 training | Temperature scaling, reliability diagrams, selective classification | Energy and OOD metrics |
| 3 | Final checkpoint, clean logits, model metrics | Fit T on validation, clean calibration and selective experiments | SVHN and all 15 corruption conditions, export logits |
| 4 | Training analysis and report | Corruption calibration, risk-coverage curves, AURC | OOD before/after T, robustness results |
| 5 | Joint integration, verification, README, report, slides and rehearsal | Joint | Joint |

Day 1: agree on the data contract, run smoke tests, freeze runtime versions.
Day 2-4: small PRs and daily integration; share checkpoints and logits early.
Day 3: final checkpoint hash must match all reported evaluations.
Day 4: jointly compare calibration versus OOD and selective prediction.
Day 5: verify every figure and table is traceable to an experiment.

Core: one model, CIFAR-10, SVHN, Gaussian noise / motion blur / fog at all
five severity levels, calibration, OOD, risk-coverage.
Optional only after core completion: multiple seeds, CIFAR-100, ViT, demo.
