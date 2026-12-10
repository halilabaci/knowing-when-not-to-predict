"""Evaluate seed 42 CIFAR-10 versus SVHN with raw and validation-scaled logits."""

import argparse
import csv
import hashlib
import json
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.calibration.temperature_scaling import load_temperature
from src.common.scores import energy, maxlogit, msp
from src.common.utils import validate_logits
from src.ood.metrics import ID_ACCEPTANCE_TARGET, evaluate_scores


_SEED = 42
_ID_COUNT = 10_000
_OOD_COUNT = 26_032


def _load_test_logits(path: Path, count: int) -> tuple[np.ndarray, str]:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            logits, labels, ids = (data[key] for key in ("logits", "labels", "sample_ids"))
    if logits.shape != (count, 10) or logits.dtype != np.float32:
        raise ValueError(f"{path}: expected float32 logits with shape ({count}, 10).")
    if labels.shape != (count,) or labels.dtype != np.int64:
        raise ValueError(f"{path}: expected int64 labels with shape ({count},).")
    if ids.shape != (count,) or ids.dtype != np.int64 or ids.min() != 0 or ids.max() != count - 1:
        raise ValueError(f"{path}: expected int64 sample IDs covering 0..{count - 1}.")
    logits, _, _ = validate_logits(logits, labels, ids)
    return logits, digest


def _verify_provenance(run, dataset: str, npz_sha256: str, count: int) -> str:
    inventory = run.get("output_inventory")
    if not isinstance(inventory, dict):
        raise ValueError("Run manifest has no output inventory.")
    key = "test" if dataset == "cifar10" else "svhn"
    if key == "svhn" and key not in inventory:
        return "unverified"
    entry = inventory.get(key)
    checkpoint_sha256 = run["checkpoint_sha256"]
    expected = {"dataset": dataset, "split": "test", "count": count, "checkpoint_sha256": checkpoint_sha256}
    if not isinstance(entry, dict) or any(entry.get(field) != value for field, value in expected.items()):
        raise ValueError(f"Run manifest has no matching {dataset} test output record.")
    recorded_digest = entry.get("npz_sha256")
    if dataset == "cifar10" and recorded_digest is None:
        # The original seed 42 run recorded the clean NPZ digest during robustness evaluation.
        robustness = run.get("robustness_evaluation", {})
        if isinstance(robustness, dict) and (
            robustness.get("seed"), robustness.get("checkpoint_sha256")
        ) == (_SEED, checkpoint_sha256):
            recorded_digest = robustness.get("clean_logits_sha256")
    if key == "svhn" and recorded_digest is None:
        return "unverified"
    if recorded_digest != npz_sha256:
        raise ValueError(f"{dataset} NPZ SHA-256 does not match its run manifest record.")
    return "verified"


def _plot_results(scores, metrics, roc_path: Path, distributions_path: Path) -> None:
    from matplotlib.figure import Figure

    roc = Figure(figsize=(6.6, 5.5), layout="constrained")
    axis = roc.subplots()
    colors = {"MSP": "#2366a4", "MaxLogit": "#956013", "Energy": "#14796a"}
    titles = {}
    for case, result in metrics.items():
        method, source, temperature = case
        title = method
        if source == "validation":
            title = f"{method}, validation T={temperature:.4f}"
        elif source == "fixed":
            title = f"{method}, T=1"
        titles[case] = title
        axis.plot(result.roc_fpr, result.roc_tpr, color=colors[method],
                  linestyle="--" if source == "validation" else "-", linewidth=2,
                  label=f"{title} (AUROC {result.auroc:.3f})")
    axis.plot((0, 1), (0, 1), color="0.55", linestyle="--", linewidth=1, label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate (CIFAR-10 flagged as OOD)",
             ylabel="True positive rate (SVHN detected)", title="Seed 42 | CIFAR-10 vs SVHN ROC")
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right", frameon=False)
    roc.savefig(roc_path, dpi=160)

    distributions = Figure(figsize=(11, 7.8), layout="constrained")
    distributions.suptitle("Seed 42 | OOD score distributions (higher means more OOD)")
    axes = distributions.subplots(2, 3)
    axes[1, 1].set_axis_off()
    positions = ((0, 0), (1, 0), (0, 1), (0, 2), (1, 2))
    for position, (case, (id_scores, ood_scores)) in zip(positions, scores.items(), strict=True):
        axis = axes[position]
        axis.hist((id_scores, ood_scores), bins=40, density=True, histtype="step", linewidth=1.7,
                  color=("#2366a4", "#ad5426"), label=("CIFAR-10 (ID)", "SVHN (OOD)"))
        axis.axvline(metrics[case].fpr95_threshold, color="0.35", linestyle="--", linewidth=1.1,
                     label="95% ID cutoff")
        axis.set(title=titles[case], xlabel="OOD score")
        axis.grid(axis="y", alpha=0.2)
    axes[0, 0].set_ylabel("Density")
    axes[1, 0].set_ylabel("Density")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    distributions.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    distributions.savefig(distributions_path, dpi=160)


def evaluate_ood(
    id_path: Path,
    ood_path: Path,
    results_root: Path,
    *,
    run_path: Path = Path("outputs/run.json"),
    temperature_path: Path = Path("outputs/temperature.json"),
    checkpoint: Path | None = None,
    checkpoint_sha256: str = "",
) -> Path:
    """Write the Seed 42 OOD reports and return the CSV path."""
    run = json.loads(run_path.read_text(encoding="utf-8-sig"))
    if not isinstance(run, dict) or run.get("seed") != _SEED:
        raise ValueError(f"{run_path}: expected a seed {_SEED} run manifest.")
    if checkpoint is None:
        checkpoint = Path(run["checkpoint"].replace("\\", "/"))
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != run.get("checkpoint_sha256") or (checkpoint_sha256 and digest != checkpoint_sha256):
        raise ValueError("Checkpoint SHA-256 does not match the run manifest or requested hash.")
    temperature = load_temperature(temperature_path, digest, seed=_SEED)
    id_logits, id_sha256 = _load_test_logits(id_path, _ID_COUNT)
    ood_logits, ood_sha256 = _load_test_logits(ood_path, _OOD_COUNT)
    id_count, ood_count = len(id_logits), len(ood_logits)
    _verify_provenance(run, "cifar10", id_sha256, id_count)
    ood_provenance = _verify_provenance(run, "svhn", ood_sha256, ood_count)
    if ood_provenance == "unverified":
        print("Warning: SVHN checkpoint provenance is unverified in the run manifest.", file=sys.stderr)

    scorers = {
        ("MSP", "fixed", 1.0): partial(msp, T=1.0),
        ("MSP", "validation", temperature): partial(msp, T=temperature),
        ("MaxLogit", "raw", 1.0): maxlogit,
        ("Energy", "fixed", 1.0): partial(energy, T=1.0),
        ("Energy", "validation", temperature): partial(energy, T=temperature),
    }
    scores = {case: (score(id_logits), score(ood_logits)) for case, score in scorers.items()}
    metrics = {case: evaluate_scores(*pair) for case, pair in scores.items()}
    rows = [
        {
            "seed": _SEED,
            "checkpoint_sha256": digest,
            "method": method,
            "temperature": temperature,
            "temperature_source": source,
            "auroc": result.auroc,
            "aupr_out": result.aupr_out,
            "fpr95": result.fpr95,
            "id_acceptance": result.id_acceptance,
            "id_acceptance_target": ID_ACCEPTANCE_TARGET,
            "fpr95_threshold": result.fpr95_threshold,
            "id_count": id_count,
            "ood_count": ood_count,
            "ood_prevalence": ood_count / (id_count + ood_count),
            "id_npz_sha256": id_sha256,
            "ood_npz_sha256": ood_sha256,
            "ood_checkpoint_provenance": ood_provenance,
        }
        for (method, source, temperature), result in metrics.items()
    ]

    csv_path = results_root / "tables/ood_seed42.csv"
    roc_path = results_root / "figures/ood_roc_seed42.png"
    distributions_path = results_root / "figures/ood_score_distributions_seed42.png"
    paths = (roc_path, distributions_path, csv_path)
    with ExitStack() as cleanup:
        staged_paths = []
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}-", suffix=path.suffix, delete=False) as file:
                staged = Path(file.name)
            cleanup.callback(staged.unlink, missing_ok=True)
            staged_paths.append(staged)

        staged_roc, staged_distributions, staged_csv = staged_paths
        _plot_results(scores, metrics, staged_roc, staged_distributions)
        with staged_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for staged, path in zip(staged_paths, paths, strict=True):
            staged.replace(path)
    return csv_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id-logits", type=Path, default=Path("outputs/test_logits.npz"))
    parser.add_argument("--ood-logits", type=Path, default=Path("outputs/svhn_logits.npz"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--run-manifest", type=Path, default=Path("outputs/run.json"))
    parser.add_argument("--temperature-json", type=Path, default=Path("outputs/temperature.json"))
    parser.add_argument("--checkpoint", type=Path, help="Override the checkpoint path from the run manifest.")
    parser.add_argument("--checkpoint-sha256", default="", help="Also check the checkpoint against this hash.")
    args = parser.parse_args(argv)
    try:
        path = evaluate_ood(
            args.id_logits, args.ood_logits, args.results_root,
            run_path=args.run_manifest, temperature_path=args.temperature_json,
            checkpoint=args.checkpoint, checkpoint_sha256=args.checkpoint_sha256,
        )
    except (OSError, ValueError, KeyError, ImportError, OverflowError) as error:
        parser.exit(1, f"OOD evaluation failed: {error}\n")
    print(f"Wrote OOD metrics to {path} and figures to {args.results_root / 'figures'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
