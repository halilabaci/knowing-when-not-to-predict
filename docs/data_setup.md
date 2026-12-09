# Dataset download, verification and shared storage

## Storage policy

**GitHub holds code, configuration, tests, documentation and small result tables/figures.** Download datasets into an ignored local `data/` directory (or a separate configurable root). Keep checkpoints, raw logits and split indices in team-controlled shared storage, not in Git. Do not force-add ignored data. The repository is public by team decision. Keep storage links with private access tokens and personal information outside Git.

## 1. Install once

Clone the repository, switch to your assigned feature branch and sync main as described in [CONTRIBUTING.md](../CONTRIBUTING.md). Run commands from the repository root. Python 3.11 or 3.12 recommended. Install Git and a compatible PyTorch/torchvision pair for your CPU or GPU using [PyTorch's installation guide](https://pytorch.org/get-started/locally/).

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest
```

If script activation is blocked, use `.\.venv\Scripts\python.exe` instead of `python` for pip, tests and the commands below. Linux/macOS: activate with `source .venv/bin/activate`. On Colab/Kaggle use the compatible GPU runtime pair; do not blindly reinstall a working CUDA installation. Check your environment:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA:', torch.cuda.is_available())"
python -m pip freeze
```

Verify the shared compatible runtime and pin agreed package versions once (current starter requirements remain ranges until verified). Record the environment reference in each run.json. CPU is sufficient for download, verification and Person 2's metric development. GPU is strongly recommended for training and useful for large-scale inference. See [technical guide](technical_guide.md) for the model configuration and further setup.

## 2. Download only what your role needs

| Dataset | Person 1 | Person 2 | Person 3 | Source |
|---|---|---|---|---|
| CIFAR-10 | Train/validation/test | Not required (uses logits) | Clean test (automatically prepared with CIFAR-10-C) | [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) |
| SVHN | Test split for additional seeds / primary handoff | Not required | Test split only | [SVHN](http://ufldl.stanford.edu/housenumbers/) |
| CIFAR-10-C | Additional-seed inference; reuse verified cache if available | Not required (uses logits) | Gaussian noise, motion blur, fog; severities 1–5 | [Zenodo record](https://zenodo.org/records/2535967) |

**Person 1 — prepare CIFAR-10 first for day 1 training:**

```bash
python scripts/download_data.py --dataset cifar10
python scripts/verify_data.py --dataset cifar10
```

**Person 2:** No image download required. Run `python -m pytest` and work with synthetic logits until Person 1 provides `val_logits.npz` and `test_logits.npz` and Person 3 provides the corruption logits. Follow [data contract](data_contract.md).

**Person 3 — primary OOD/corruption; Person 1 — extra-seed inference:**

```bash
python scripts/download_data.py --dataset svhn
python scripts/download_data.py --dataset cifar10c
python scripts/verify_data.py --dataset svhn
python scripts/verify_data.py --dataset cifar10c
```

Person 1 can use the same commands or a verified local/shared cache when running seeds 43/44; avoid duplicate downloads if the team shares a runtime. Coordinate primary SVHN inference with Person 3. The CIFAR-10-C command also obtains the official clean CIFAR-10 test set for label-alignment checks (the official CIFAR-10 archive contains both train and test files). The download command does not create the 45k/5k split. The CIFAR-10 loader produces the indices; Person 1 saves and shares them from the training workflow. SVHN downloads only `test_32x32.mat`.

**All datasets (convenient for Persons 1 and 3 if disk/network permit):**

```bash
python scripts/download_data.py --dataset all
python scripts/verify_data.py --dataset all
```

`verify_data.py` performs no downloads and fails with a nonzero exit code if files are missing or invalid. Use the dataset-specific verification command if you did not download everything. Valid existing datasets are reused.

## 3. CIFAR-10-C archive and verification

The official `CIFAR-10-C.tar` is approximately 2.9 GB; **do not download CIFAR-10-P**. Allow at least 5 GB free for all datasets and temporary extraction (more for model training and checkpoints). The automated script streams the archive to a temporary `.part` file, checks the published archive MD5 `56bf5dcef84df0e2308c6dcbcbbd8499`, and extracts only the required three corruption arrays and labels. It checks the arrays before promoting them to the data directory, and stores SHA-256 hashes of extracted files in a local `source_manifest.json`. Newly downloaded archives are removed after successful extraction unless `--keep-archive` is passed. Existing/manual archives are not deleted.

The verifier checks counts, image dtype/shape, labels and severity alignment against the official clean CIFAR-10 test labels, and extracted hashes when the manifest is present. CIFAR-10-C images: `(50000, 32, 32, 3)`, uint8, per corruption. Severity s maps to rows `[(s-1)*10000:s*10000]`. Accept either 10,000 shared labels or 50,000 repeated labels, but verify against the original clean test labels. There are 15 conditions × 10,000 examples = 150,000 evaluated images. Existing manually extracted arrays without the manifest can pass structural checks, but their original archive provenance is not verified. Use the official archive for verified provenance.

If the network download fails or is slow, manually download **CIFAR-10-C.tar** from the [official Zenodo page](https://zenodo.org/records/2535967), then pass its path (PowerShell example):

```powershell
python scripts/download_data.py --dataset cifar10c --archive "$HOME\Downloads\CIFAR-10-C.tar"
python scripts/verify_data.py --dataset cifar10c
```

To keep the archive for reuse:

```bash
python scripts/download_data.py --dataset cifar10c --keep-archive
```

For CIFAR-10 and SVHN, torchvision handles downloads and its integrity checks. If their servers are unavailable, obtain the original official archive/file and place it under your chosen data root: `cifar-10-python.tar.gz` or `test_32x32.mat`. Then rerun the appropriate downloader. SVHN requires SciPy; torchvision remaps digit zero to label 0. Never compare SVHN digit labels with CIFAR-10 predicted classes.

## 4. Expected local files

```text
data/
├── .gitkeep
├── cifar-10-batches-py/       # Official CIFAR-10
├── cifar-10-python.tar.gz     # May be retained by torchvision
├── test_32x32.mat             # SVHN test
└── CIFAR-10-C/
    ├── gaussian_noise.npy
    ├── motion_blur.npy
    ├── fog.npy
    ├── labels.npy
    └── source_manifest.json # Local integrity metadata
```

Only `.gitkeep` is tracked. The scripts prepare and verify data. Person 1 wires the CIFAR-10 loader into training, and Person 3 implements the SVHN and CIFAR-10-C inference loaders. Use the shared class order and normalization in `src/common/datasets.py`. Keep the clean official 10k test separate, fit the split and temperature only on the appropriate training/validation data, and apply deterministic transforms to evaluation inputs.

## 5. Alternate data location and cloud runtimes

Default root is the repository's `data/` folder, independent of the current shell directory. Override it when disk space is limited:

```powershell
python scripts/download_data.py --dataset cifar10 --data-root "D:\MLData\knowing-when-not-to-predict"
python scripts/verify_data.py --dataset cifar10 --data-root "D:\MLData\knowing-when-not-to-predict"
```

On Colab, after cloning and changing into the repository root, use a notebook cell with `!python scripts/download_data.py --dataset cifar10 --data-root /content/project-data`. Kaggle: use a writable location such as `/kaggle/working/project-data`, enable internet if allowed, and persist necessary artifacts before the session ends. Alternatively supply a local cache or approved mounted drive. Keep your training/inference loader's data root consistent with the CLI override; the downloader does **not** rewrite `configs/resnet18.yaml`. If you choose a custom root, pass it to the training/evaluation code once those CLIs exist or set it in your local run configuration. Do not commit personal absolute paths.

## 6. Shared Drive: exchange artifacts, not full datasets

Create one team-owned or shared-access folder; invite the two teammates with appropriate permissions. Optional raw dataset cache is useful if cloud sessions repeatedly download large files, but not required. Before sharing a dataset cache, check the dataset's terms and attribution. Keep personal files out of this folder. Suggested structure:

```text
Knowing-When-Not-to-Predict/
├── checkpoints/
│   ├── provisional/
│   ├── resnet18_seed42.pth   # primary
│   ├── resnet18_seed43.pth
│   └── resnet18_seed44.pth
├── splits/
│   ├── train_indices.npy
│   └── val_indices.npy
├── outputs/
│   ├── run.json              # seed 42
│   ├── temperature.json
│   ├── val_logits.npz
│   ├── test_logits.npz
│   ├── svhn_logits.npz
│   ├── corruptions/          # 15 NPZ files
│   ├── seed43/               # same layout, own run.json and temperature.json
│   ├── seed44/               # same layout, own run.json and temperature.json
│   └── mixed/                # results, labeled by seed/method
└── reports/
```

- Person 1 supplies the primary seed-42 checkpoint, split indices, clean logits and run.json by day 2 morning; coordinates primary SVHN logits with Person 3, and supplies seed 43/44 outputs later.
- Person 3 reuses the seed-42 checkpoint and provides primary corruption logits and reusable loaders/scores. Record output inventory in the primary run.json rather than making one manifest per condition.
- Person 2 fits T on clean validation only and shares primary `temperature.json` and reusable calibration/selective routines. Person 1 fits separate T values on the corresponding validation logits for seeds 43/44, then produces mean/std, probability ensemble and mixed stream results.

Copy/download the relevant artifacts into each local runtime's expected `checkpoints/` and `outputs/` paths or pass configured artifact paths. Keep provisional results separate from final runs and never mix seeds/checkpoint hashes. See the [V2 data contract](data_contract.md) for exact artifact paths. Check SHA-256, split, shape and sample IDs before computing any reported metric. Do not assume a Drive mount is fast enough for random training I/O; copy data into runtime-local storage when practical.

## 7. Troubleshooting and safety checks

| Issue | What to do |
|---|---|
| No CUDA | Download/verify on CPU; use GPU runtime for training |
| ImportError / torchvision operator error | Install a compatible torch/torchvision pair; run pip check |
| Slow Zenodo or network failure | Use manual official tar and `--archive`; do not use an unrelated mirror silently |
| Archive MD5 mismatch | Delete or replace only the invalid archive; download official file again |
| Extracted SHA-256 / shape / label mismatch | Keep questionable files out of experiments; re-extract from verified archive with `--archive` or move the bad CIFAR-10-C folder aside and rerun downloader |
| Disk full | Choose another data root; clean failed temporary files if necessary; do not remove shared final experiment artifacts |
| Git shows data files | Check path and ignore rules with `git check-ignore -v data/CIFAR-10-C/fog.npy`; never use `git add -f` for datasets |
| Unexpected missing arrays | Verify your selected dataset and correct `--data-root`; Person 2 does not need full images |

Before starting training, Person 1 verifies CIFAR-10. Before final inference, Person 3 verifies SVHN and CIFAR-10-C. Record the dataset root policy, official sources and verification status in the run metadata; record actual experiment results only after evaluation. Synthetic tests verify the code paths without downloading gigabytes. Each team member must run the applicable real dataset commands in their own environment.
