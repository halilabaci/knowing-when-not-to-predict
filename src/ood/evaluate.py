"""Evaluate Seed 42 CIFAR-10 versus SVHN using unscaled logits."""

import argparse
import csv
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.common.scores import energy, maxlogit, msp
from src.common.utils import load_logits
from src.ood.metrics import ID_ACCEPTANCE_TARGET, evaluate_scores


_TEMPERATURE = 1.0
_SCORERS = {
    "MSP": partial(msp, T=_TEMPERATURE),
    "MaxLogit": maxlogit,
    "Energy": partial(energy, T=_TEMPERATURE),
}


def _plot_results(scores, metrics, roc_path: Path, distributions_path: Path) -> None:
    from matplotlib.figure import Figure

    roc = Figure(figsize=(6.6, 5.5), layout="constrained")
    axis = roc.subplots()
    styles = (("#2366a4", "-"), ("#956013", "-"), ("#14796a", "--"))
    for (method, result), (color, linestyle) in zip(metrics.items(), styles, strict=True):
        axis.plot(result.roc_fpr, result.roc_tpr, color=color, linestyle=linestyle, linewidth=2,
                  label=f"{method} (AUROC {result.auroc:.3f})")
    axis.plot((0, 1), (0, 1), color="0.55", linestyle="--", linewidth=1, label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate (CIFAR-10 flagged as OOD)",
             ylabel="True positive rate (SVHN detected)", title="Seed 42 | CIFAR-10 vs SVHN ROC")
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right", frameon=False)
    roc.savefig(roc_path, dpi=160)

    distributions = Figure(figsize=(11, 4.4), layout="constrained")
    distributions.suptitle("Seed 42 | OOD score distributions (higher means more OOD)")
    for axis, (method, (id_scores, ood_scores)) in zip(distributions.subplots(1, 3), scores.items(), strict=True):
        axis.hist((id_scores, ood_scores), bins=40, density=True, histtype="step", linewidth=1.7,
                  color=("#2366a4", "#ad5426"), label=("CIFAR-10 (ID)", "SVHN (OOD)"))
        axis.axvline(metrics[method].fpr95_threshold, color="0.35", linestyle="--", linewidth=1.1,
                     label="95% ID cutoff")
        axis.set(title=method, xlabel=f"{method} score")
        axis.grid(axis="y", alpha=0.2)
    distributions.axes[0].set_ylabel("Density")
    handles, labels = distributions.axes[-1].get_legend_handles_labels()
    distributions.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    distributions.savefig(distributions_path, dpi=160)


def evaluate_ood(id_path: Path, ood_path: Path, results_root: Path, *, checkpoint_sha256: str = "") -> Path:
    """Write the Seed 42 OOD reports and return the CSV path."""
    id_logits, _, _ = load_logits(id_path)
    ood_logits, _, _ = load_logits(ood_path)
    scores = {method: (score(id_logits), score(ood_logits)) for method, score in _SCORERS.items()}
    metrics = {method: evaluate_scores(*pair) for method, pair in scores.items()}
    id_count, ood_count = len(id_logits), len(ood_logits)
    rows = [
        {
            "seed": 42,
            "checkpoint_sha256": checkpoint_sha256,
            "method": method,
            "temperature": _TEMPERATURE,
            "auroc": result.auroc,
            "aupr_out": result.aupr_out,
            "fpr95": result.fpr95,
            "id_acceptance": result.id_acceptance,
            "id_acceptance_target": ID_ACCEPTANCE_TARGET,
            "fpr95_threshold": result.fpr95_threshold,
            "id_count": id_count,
            "ood_count": ood_count,
            "ood_prevalence": ood_count / (id_count + ood_count),
        }
        for method, result in metrics.items()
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
    parser.add_argument("--checkpoint-sha256", default="", help="Checkpoint provenance to record in the CSV.")
    args = parser.parse_args(argv)
    try:
        path = evaluate_ood(args.id_logits, args.ood_logits, args.results_root, checkpoint_sha256=args.checkpoint_sha256)
    except (OSError, ValueError, KeyError, ImportError, OverflowError) as error:
        parser.exit(1, f"OOD evaluation failed: {error}\n")
    print(f"Wrote OOD metrics to {path} and figures to {args.results_root / 'figures'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
