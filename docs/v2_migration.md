# V2 migration notes

Reference: `Proje_Yol_Haritasi_v2.docx` (10-page team roadmap). This update is an overlay for the existing `knowing-when-not-to-predict` repository, not a replacement repository and not a trained model. Apply on a clean branch after checking the latest code/PRs. If the repository has changed, compare and merge rather than blindly overwriting. The roadmap supersedes conflicting V1 text.

## What changed

- All project documents now use seed 42 as the primary run and seeds 43/44 as required repeat runs, primary checkpoint day 1, three-score rejection, five OOD comparisons, mixed stream, probability ensemble and three primary research questions.
- V2 configuration adds a seed list, split seed, score lists, mixed coverage settings and ensemble settings. The training CLI consumes the model, data and training configuration.
- The four dataset helper scripts and existing dataset tests are retained unchanged. Dataset list and official download sources did not change. Persons 1 and 3 need raw data for their respective inference tasks; Person 2 works from NPZ files.
- Added the shared `src/common/scores.py` and score-direction tests. No changes to existing team training/calibration/OOD/robustness/selective implementations. Person 3 should use the common module in OOD runner rather than duplicate formulas.
- PR policy, one run.json per seed, proposal/report and the day 4 experiment freeze follow V2. The team chose to keep the GitHub repository public. This decision updates the visibility guidance only. Experiment artifacts and private access links remain outside Git.

## Technical conventions to confirm together

The roadmap defines the scope; the following are implementation choices to resolve ambiguities consistently. Confirm in the team before running final experiments; update config and protocol together if changed.

| Detail | Proposed convention |
|---|---|
| Split | Fixed split seed 42 across training seeds to isolate training randomness. |
| Temperatures | Fit a separate T per model on its own clean validation logits. |
| Extra seed summary | Sample standard deviation (ddof=1); report all runs and n. |
| Mixed IDs | Unique composite identity `(condition, original_id)`; deterministic tie ordering. |
| Mixed Risk@80/90% | Descriptive ranked prefixes, not thresholds selected on test data. |
| Probability ensemble | Raw probability mean, MSP metrics only; calibrated ensemble optional and separately labeled. No MaxLogit/Energy from averaged probabilities. |
| Primary SVHN handoff | Person 1 produces the logits using Person 3's loader as scheduled on day 2; Person 3 consumes them for OOD analysis, or generates them once if the team agrees. |
| MaxLogit | Raw `-max(z)` for OOD and positive raw max for confidence, independent of T. |

## What remains

Validate the actual shared Python/GPU environment, pin compatible requirements once, verify real downloads, measure the first epoch, finish evaluation loaders and research runners (including ECE/AURC/FPR95 tests), produce real experiment outputs, integrate via PR and complete the proposal, report and slides. Existing smoke tests are retained.

If integrating from an older V1 update, rename or regenerate the primary checkpoint to `resnet18_seed42.pth` only if its identity/config really match; update referencing commands and run.json. Do not use a filename change to disguise a different checkpoint. Preserve existing code and artifacts, check hashes and rerun tests.
