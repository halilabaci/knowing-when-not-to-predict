# Contributing and team workflow — V2

The repository is public by team decision. Keep experiment artifacts, access credentials and private sharing links outside Git. Accept the collaborator invitation before pushing. Use your feature branch, not direct commits to main.

## Clone and sync

```bash
git clone https://github.com/halilabaci/knowing-when-not-to-predict.git
cd knowing-when-not-to-predict
git fetch origin
git switch feature/model-training
```

Person 2 uses `feature/calibration`; Person 3 uses `feature/ood-robustness`. If tracking is not inferred and no local branch exists, use `git switch -c feature/calibration --track origin/feature/calibration` with your branch. Authenticate before pushing. Use your verified or GitHub noreply commit email.

With a clean working tree on your feature branch (commit/stash your own changes first):

```bash
git fetch origin
git pull --ff-only
git merge origin/main
```

Repeat after each merge. Resolve conflicts with the file owner. Prefer normal merge commits and retain feature branches; never force-push shared branches. If histories diverge, inspect `git log --oneline --graph --all -15` and coordinate recovery rather than resetting someone else's work.

## Commit and push

Example for Person 2 (substitute the files actually changed and your branch):

```bash
git status
git diff
git add src/calibration/metrics.py tests/test_calibration.py
git diff --cached
python -m pytest
git commit -m "feat(calibration): implement ECE"
git push -u origin feature/calibration
```

One meaningful change per commit, in English: `feat(training): add seeded CIFAR-10 split`, `fix(ood): correct score direction`, `test(selective): handle zero coverage`, `docs(protocol): define FPR95 convention`, `chore(env): pin verified environment`. Do not blindly stage files.

## PR and review (simplified V2 policy)

Open small daily PRs: base `main`, compare your feature branch. Short description: what changed, how to run, limitations/handoffs. Use the PR template. A member may merge their own module-only PR after checking tests and conflicts. Shared files (including `src/common/`, config, data/score contract, shared setup) require one teammate's review. Coordinate overlap; Person 3 owns shared score functions, Person 1 owns other common pipeline code. Use normal merge commits and keep branches; sync main afterward. The owner can configure branch protection compatible with this workflow; no protection is assumed. Do not bypass course rules.

Review: correct split/score direction? Tests pass or limitations stated? Shared interfaces agreed? No large/private artifacts? Commands documented? Actual results distinguished from synthetic inputs?

## Technical checks and storage

Focus new research unit tests on ECE, AURC, FPR95 and score direction. Retain existing smoke/data integrity tests; run `python -m pytest` before a merge. Use meaningful Python names, stable numerical operations, pathlib paths and reproducible seeds. Avoid notebook-only core logic; document runnable commands. Pin dependency versions once after verifying the agreed compatible runtime. Use one run.json per seed, not a separate manifest per condition.

Datasets, checkpoints, split arrays, raw logits, private storage links and credentials stay outside Git. Inspect staged files even when .gitignore exists. Commit small sanitized CSV/JSON summaries, figures, source and documentation. Clear large notebook outputs. Do not force-add ignored files.

Conflict recovery: run `git status`, resolve markers with the owner, `git add <resolved-file>`, `git commit`, test and push; `git merge --abort` to abandon a merge (preserve own work). Unstage accidental files via `git restore --staged <path>`; if a credential was pushed, rotate it immediately and coordinate cleanup.

Definition of done: working module, relevant checks, documented command and input/output, actual results where applicable, PR following the above review rules, report section and updated docs. No mock numbers in final results.
