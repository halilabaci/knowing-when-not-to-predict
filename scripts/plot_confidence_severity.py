"""Plot raw and validation-scaled confidence from the calibration CSV."""

import argparse
import csv
from math import isfinite
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from src.calibration.corruption_calibration import CORRUPTIONS, SEVERITIES


def confidence_figure(csv_path: Path) -> Figure:
    """Plot clean test and every corruption at both recorded temperatures."""
    clean = ("cifar10", "clean", 0)
    sources = ("T=1", "validation_T")
    conditions = {clean}
    conditions.update(("cifar10c", c, s) for c in CORRUPTIONS for s in SEVERITIES)
    required = {(*condition, source) for condition in conditions for source in sources}
    rows = {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["dataset"], row["corruption"], int(row["severity"]), row["temperature_source"])
            if key in required:
                if key in rows:
                    raise ValueError(f"Duplicate calibration row: {key}.")
                rows[key] = row
    if required - rows.keys():
        raise ValueError(f"Missing calibration rows: {sorted(required - rows.keys())}.")

    runs = {(row["seed"], row["checkpoint_sha256"]) for row in rows.values()}
    if len(runs) != 1:
        raise ValueError("Calibration rows must use one seed and checkpoint.")
    seed, _ = runs.pop()
    temperatures = {source: float(rows[(*clean, source)]["temperature"]) for source in sources}
    if temperatures["T=1"] != 1.0 or not isfinite(temperatures["validation_T"]) or temperatures["validation_T"] <= 0:
        raise ValueError("Expected T=1 and a positive, finite validation temperature.")
    for key, row in rows.items():
        if float(row["temperature"]) != temperatures[key[-1]] or not 0 <= float(row["mean_confidence"]) <= 1:
            raise ValueError(f"Inconsistent temperature or invalid confidence: {key}.")

    figure = Figure(figsize=(11, 4.1), layout="constrained")
    figure.suptitle(f"Mean confidence by corruption severity | Seed {seed}")
    axes = figure.subplots(1, len(CORRUPTIONS), sharey=True)
    severity = (0, *SEVERITIES)
    styles = (
        ("#2366a4", "-", "o", "T=1"),
        ("#ad5426", "--", "s", f"Validation T={temperatures['validation_T']:.4f}"),
    )
    for corruption, axis in zip(CORRUPTIONS, axes, strict=True):
        series = [clean, *(("cifar10c", corruption, s) for s in SEVERITIES)]
        for source, (color, line, marker, label) in zip(sources, styles, strict=True):
            values = [float(rows[(*condition, source)]["mean_confidence"]) for condition in series]
            axis.plot(severity, values, color=color, linestyle=line, marker=marker, label=label)
        axis.set(title=corruption.replace("_", " ").title(), xlabel="Corruption severity")
        axis.set_xticks(severity, ["0 (clean)", *map(str, SEVERITIES)])
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(top=1)
    axes[0].set_ylabel("Mean max softmax probability")
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    return figure


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-csv", type=Path, default=Path("results/tables/calibration_seed42.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/figures/confidence_severity_seed42.png"))
    args = parser.parse_args(argv)
    figure = confidence_figure(args.calibration_csv)
    figure.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
