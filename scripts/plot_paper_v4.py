"""Draw both v4 figures from seed-level CSV files, without logits or weights."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def severity(data, key, choices, metric, axis):
    data["severity"] = data.condition.str.extract(r"_s(\d)$")[0].fillna("0").astype(int)
    # Average corruptions within a model before computing the across-model SD.
    means = data.groupby(["seed", "severity", key])[metric].mean().unstack(key)
    for (name, label), marker in zip(choices, "os^"):
        series = means[name].groupby(level="severity")
        axis.errorbar(series.mean().index, series.mean(), yerr=series.std(),
                      marker=marker, capsize=3, label=label)
    axis.set_xlabel("Corruption severity (0 = clean)")
    axis.set_ylabel(metric.upper())
    axis.grid(alpha=.2)
    axis.legend(loc="upper left", fontsize=9)


def plot(source, out):
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    axes[0].set_title("Calibration under shift")
    axes[1].set_title("Selective ranking under shift")
    severity(pd.read_csv(source / "calibration.csv"), "mode",
             [("raw", "MSP, T = 1"), ("fitted", "MSP, fitted T")], "ece", axes[0])
    severity(pd.read_csv(source / "ranking.csv"), "score",
             [("MSP", "MSP, T = 1"), ("MSP_fitted", "MSP, fitted T"),
              ("Energy", "Energy, T = 1")], "aurc", axes[1])
    fig.savefig(out / "figure-1.png", dpi=220)
    plt.close(fig)

    frame = pd.read_csv(source / "mixtures.csv")
    grouped = frame.groupby(["clean_pct", "corrupt_pct", "svhn_pct", "score"])
    avg = grouped.aurc.mean().unstack("score").reset_index()
    x = (avg.corrupt_pct + .5 * avg.svhn_pct) / 100
    y = np.sqrt(3) / 2 * avg.svhn_pct / 100
    fig, ax = plt.subplots(figsize=(8, 5.4), layout="constrained")
    ax.plot([0, .5, 1, 0], [0, np.sqrt(3) / 2, 0, 0], "k-", lw=1, zorder=0)
    dots = ax.scatter(x, y, c=avg.MSP_fitted - avg.MSP, s=110, edgecolor=".25",
                      linewidth=.6, vmin=-.0008, vmax=.0008, cmap="coolwarm")
    for x0, y0, text in [(0, -.07, "Clean"), (1, -.07, "Corrupted"), (.5, .92, "OOD")]:
        ax.text(x0, y0, text, ha="center")
    ax.axis("equal")
    ax.axis("off")
    ax.set_title("Mean change in weighted MSP AURC (fitted T minus T = 1)", pad=23)
    fig.colorbar(dots, ax=ax, shrink=.8, label="Weighted AURC difference")
    fig.savefig(out / "figure-2.png", dpi=220, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("results/paper_v4"))
    parser.add_argument("--out", type=Path, default=Path("results/reproduction_v4/figures"))
    args = parser.parse_args()
    plot(args.source, args.out)
