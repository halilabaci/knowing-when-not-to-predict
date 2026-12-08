# Technical setup and repository guide

## Environment

Python 3.11/3.12, Git, VS Code or equivalent, PyTorch/torchvision, NumPy, pandas, SciPy, scikit-learn, matplotlib, PyYAML, tqdm and pytest. Use a compatible torch/torchvision pair. CUDA GPU strongly recommended for training; CPU is fine for metric tests. Colab/Kaggle GPU availability and sessions vary; check day 1. Allow space for the CIFAR-10-C archive and extracted arrays.

Windows PowerShell (from root):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest
```

If activation is blocked, use `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m pytest` directly.

Linux/macOS: `python -m venv .venv`, `source .venv/bin/activate`, then the same pip/test commands. For GPU use the official PyTorch installation selector or preserve compatible preinstalled packages in Colab/Kaggle. Do not blindly replace a working GPU runtime.

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip freeze
```

Record exact package versions, Python, hardware and run configuration. The current requirements are version ranges, not a lockfile. V2 calls for pinning the agreed compatible environment once after checking CPU/GPU setup; do not pin an unverified CUDA combination. Clone into Colab/Kaggle, change to repository root, enable GPU, persist checkpoints/outputs before sessions expire.

On Windows, inherited Anaconda NumPy/SciPy packages can load a second Intel OpenMP runtime alongside PyTorch. If this produces OpenMP Error #15 and the environment uses MKL's single dynamic library, select MKL's sequential threading layer for the current PowerShell session before importing either package:

```powershell
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
& .\.venv\Scripts\python.exe -c "import torch, torchvision, numpy; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

The setting applies to MKL CPU operations. Use the same setting for the epoch benchmark and all comparable runs. The training CLI records it in the benchmark JSON and run metadata.

## Data preparation

Follow the [dataset setup guide](data_setup.md) for role-specific commands, offline verification, CIFAR-10-C archive integrity and alternate roots. From the repository root:

```bash
python scripts/download_data.py --dataset cifar10
python scripts/verify_data.py --dataset cifar10
```

Person 3 uses `--dataset svhn` and `--dataset cifar10c` (which also prepares clean test labels). Person 1 needs these two datasets too for extra-seed inference and can reuse a verified cache or prepare them after starting primary training. Person 2 works with logits, not raw images. `--dataset all` prepares every dataset. `--data-root` overrides the local dataset location; keep future loaders aligned with the same path. The existing config uses `data` by default.

Person 1 uses `src.common.datasets.build_cifar10_loaders()` to generate a seeded, disjoint 45k/5k split of the official training set. The loader uses distinct train/validation dataset instances and retains original IDs. The training CLI saves both index arrays under `splits/`. The fixed split seed is 42 for all three training seeds. Person 3 implements SVHN/CIFAR-10-C inference loaders and severity slicing.

## Model and preprocessing

`src.models.resnet.build_model()` builds ResNet18 without pretrained weights, with 3x3 first conv, stride 1, no maxpool and 10 outputs. RGB 32x32. Train random crop (padding 4), horizontal flip; all evaluation deterministic. Shared mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616). Class order in data contract. Keep YAML and code consistent.

| Setting | Initial value |
|---|---|
| Primary seed | 42 |
| Training seeds | 42, 43, 44 |
| Split seed (proposed convention) | 42, fixed for all training seeds |
| Epochs | 50, subject to GPU budget |
| Batch | 128 |
| SGD | LR 0.1, momentum 0.9, weight decay 0.0005 |
| Scheduler / loss | Cosine annealing / cross entropy |
| AMP | GPU supported only |
| ECE bins | 15 |
| Validation target coverages | 0.80, 0.90, 0.95 |

Use configs/resnet18.yaml; record deviations. No silent MixUp, label smoothing or pretraining. Measure the actual first epoch on day 1, train primary seed 42 by evening and seeds 43/44 overnight if feasible. The roadmap’s RTX 4050 timing estimate is unverified. Save best validation-accuracy checkpoint per seed, plus separate resumable state. Reduce epochs transparently if necessary. Preserve seed-42 outputs as the primary run; do not overwrite them with seed 43/44.

## What exists today?

### Train and measure the baseline

Run from the repository root after verifying CIFAR-10:

```bash
python -m src.training.train --seed 42 --device cuda --benchmark
python -m src.training.train --seed 42 --device cuda
python -m src.training.train --seed 43 --device cuda
python -m src.training.train --seed 44 --device cuda
```

The benchmark measures one complete training and validation epoch and writes `outputs/benchmarks/seed42.json`. It includes data loading for that epoch and peak CUDA tensor allocation. Use the same batch size and AMP settings for the full run. If GPU memory is limited, set `--batch-size` in both commands. Use `--epochs` for an explicitly shorter full run and record the reason in the experiment notes.

The training command writes `history.csv`, a validation-selected checkpoint and one `run.json` per seed. To continue after interruption, repeat the original full training command with `--resume`. It loads `checkpoints/.training_seed<seed>/latest.pth` and resumes after the last saved epoch. If an abrupt process kill leaves a lock, confirm the process has exited before removing its lock file.

### Export the clean baseline

After the training command has published the validation-selected checkpoint and `run.json`, evaluate that exact checkpoint:

```bash
python -m src.training.evaluate --seed 42 --device cuda
```

The evaluator verifies the checkpoint digest and saved split IDs. It writes raw validation and test logits to `outputs/val_logits.npz` and `outputs/test_logits.npz`, registers them in the run inventory, and saves accuracy, macro F1, the test confusion matrix and learning curves under `results/`. For seeds 43 and 44, use their seed number to read and write their own run directories. Use `python -m pytest` for the repository checks.

Example shared inference (requires actual loader and checkpoint):

```python
from src.common.inference import load_model, predict_logits
from src.common.utils import save_logits
model = load_model("checkpoints/resnet18_seed42.pth", device="cuda")
logits, labels, ids = predict_logits(model, loader, device="cuda")
save_logits("outputs/test_logits.npz", logits, labels, ids)
```

Use cpu when CUDA is unavailable. Loader yields (image, original label, original ID). For seeds 43/44 pass the matching checkpoint path and save under `outputs/seed43/` or `outputs/seed44/`. Do not write primary and additional runs into the same paths. See [data contract](data_contract.md).

The shared score module is tracked in [PR #1](https://github.com/halilabaci/knowing-when-not-to-predict/pull/1). Once integrated, use it with finite raw NumPy logits `(N,10)`:

```python
from src.common.scores import msp, maxlogit, energy

# logits from the common NPZ / inference API; T fitted on validation only
msp_ood = msp(logits, T=1.0)
maxlogit_ood = maxlogit(logits)
energy_ood = energy(logits, T=1.0)
msp_confidence = 1.0 - msp_ood
```

All three OOD scores are high=OOD; negate MaxLogit/Energy to obtain confidence. Apply the score functions to raw logits. The experiment protocol defines probability ensemble metrics and the mixed stream. Experiment inference commands are maintained by their respective owners.

## Troubleshooting

| Problem | Action |
|---|---|
| CUDA unavailable | Check runtime; use CPU for tests; resume saved GPU state or agree shorter baseline |
| Import mismatch | Install compatible torch/torchvision; pip check |
| ModuleNotFoundError: src | Run from root, check environment |
| NPZ error | Verify shape, finite logits, integer unique IDs |
| Checkpoint mismatch | Verify architecture, hash, config; regenerate dependent results |
| Push rejected | Check invitation, branch and remote; sync without force |
| GPU memory | Lower batch size, record change, AMP, stream arrays |
