"""Person 2 experiments E2 (calibration) and E5 (selective) from saved logits.

Usage (from the repository root):
    python -m scripts.run_calibration_selective --seed 42

Reads   outputs[/seedN]/{run.json,val_logits.npz,test_logits.npz,corruptions/*.npz}
Writes  outputs[/seedN]/temperature.json                 (handoff, not in Git)
        results/tables/{temperature,calibration,selective_thresholds,selective,aurc}_seed{N}.*
        results/figures/{reliability,ece_severity,risk_coverage}_seed{N}.png
Only clean validation logits are used to fit T and thresholds; test data is never used for tuning.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.calibration.corruption_calibration import CORRUPTIONS, calibration_rows, load_conditions
from src.calibration.metrics import calibration_summary
from src.calibration.reliability_diagram import plot_reliability
from src.calibration.temperature_scaling import fit_temperature, write_temperature_json
from src.common.utils import load_logits
from src.selective.risk_coverage import excess_aurc, optimal_aurc, risk_coverage_curve
from src.selective.selective_prediction import confidence_score, select_threshold, selective_metrics

TARGET_COVERAGES = (0.80, 0.90, 0.95)


def methods(temperature):
    """(score, temperature_source, T) combinations; MaxLogit is T-invariant and listed once."""
    return [("msp", "T=1", 1.0), ("msp", "validation_T", temperature),
            ("energy", "T=1", 1.0), ("energy", "validation_T", temperature),
            ("maxlogit", "raw", 1.0)]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def condition_name(condition):
    return "clean" if condition["corruption"] == "clean" else f"{condition['corruption']}_s{condition['severity']}"


def plot_ece_severity(path, rows, temperature):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 3.8), layout="constrained")
    clean = {r["temperature_source"]: r for r in rows if r["corruption"] == "clean"}
    for axis, metric, label in zip(figure.subplots(1, 3), ("ece", "gap", "nll"),
                                   ("ECE (15 bins)", "Mean confidence - accuracy", "NLL")):
        for color, corruption in zip(("#4C78A8", "#F58518", "#54A24B"), CORRUPTIONS):
            for source, style in (("T=1", "--"), ("validation_T", "-")):
                values = [clean[source][metric]] + [
                    r[metric] for r in rows if r["corruption"] == corruption and r["temperature_source"] == source]
                tag = "T=1" if source == "T=1" else f"T={temperature:.2f}"
                axis.plot(range(6), values, style, marker="o", color=color, label=f"{corruption}, {tag}")
        axis.set(xlabel="Severity (0 = clean)", ylabel=label)
        axis.grid(alpha=0.3)
    figure.axes[0].legend(frameon=False, fontsize=7)
    figure.savefig(path, dpi=160)


def plot_risk_coverage(path, curves):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(4.6 * len(curves), 4.2), layout="constrained")
    for axis, (title, entries) in zip(np.atleast_1d(figure.subplots(1, len(curves))), curves.items()):
        for label, curve in entries:
            axis.plot(curve.coverage, curve.risk, label=f"{label} (AURC={curve.aurc:.4f})", linewidth=1.2)
        axis.set(xlabel="Coverage", ylabel="Selective risk", title=title, xlim=(0, 1), ylim=(0, None))
        axis.grid(alpha=0.3)
        axis.legend(frameon=False, fontsize=7)
    figure.savefig(path, dpi=160)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    run_root = args.output_root if args.seed == 42 else args.output_root / f"seed{args.seed}"
    run = json.loads((run_root / "run.json").read_text(encoding="utf-8"))
    if int(run["seed"]) != args.seed:
        raise ValueError(f"{run_root / 'run.json'} is for seed {run['seed']}, not {args.seed}.")
    sha = run["checkpoint_sha256"]
    tables, figures = args.results_root / "tables", args.results_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tag = f"seed{args.seed}"

    # --- E2: fit T on clean validation only, then freeze ---
    val_path = run_root / "val_logits.npz"
    val_logits, val_labels, val_ids = load_logits(val_path)
    temperature = fit_temperature(val_logits, val_labels)
    record = write_temperature_json(run_root / "temperature.json", temperature, val_logits, val_labels,
                                    validation_path=val_path, checkpoint_sha256=sha, seed=args.seed)
    public = {k: v for k, v in record.items() if k != "validation_reference"}
    public["validation_count"] = record["validation_reference"]["count"]
    (tables / f"temperature_{tag}.json").write_text(json.dumps(public, indent=2) + "\n", encoding="utf-8")

    conditions = load_conditions(run_root)
    temperatures = {"T=1": 1.0, "validation_T": temperature}
    val_rows = [{"dataset": "cifar10_val", "corruption": "clean", "severity": 0, "temperature_source": name,
                 **calibration_summary(val_logits, val_labels, t).as_dict()} for name, t in temperatures.items()]
    cal_rows = calibration_rows(conditions, temperatures)
    for condition in conditions:  # positive T must not change predicted classes
        logits = condition["logits"].astype(np.float64)
        if not np.array_equal(logits.argmax(axis=1), (logits / temperature).argmax(axis=1)):
            raise RuntimeError(f"Temperature changed argmax for {condition_name(condition)}.")
    write_csv(tables / f"calibration_{tag}.csv",
              [{"seed": args.seed, "checkpoint_sha256": sha, **r} for r in val_rows + cal_rows])

    clean = conditions[0]
    worst = next(c for c in conditions if c["corruption"] == "gaussian_noise" and c["severity"] == 5)
    plot_reliability(figures / f"reliability_{tag}.png", [
        (clean["logits"], clean["labels"], 1.0, "Clean test, uncalibrated"),
        (clean["logits"], clean["labels"], temperature, "Clean test, validation T"),
        (worst["logits"], worst["labels"], 1.0, "Gaussian noise s5, uncalibrated"),
        (worst["logits"], worst["labels"], temperature, "Gaussian noise s5, validation T"),
    ])
    plot_ece_severity(figures / f"ece_severity_{tag}.png", cal_rows, temperature)

    # --- E5: thresholds on clean validation, frozen and applied to test conditions ---
    threshold_rows, selective_rows, aurc_rows, curves = [], [], [], {"Clean test": [], "Gaussian noise s5": []}
    for score, source, t in methods(temperature):
        val_conf = confidence_score(val_logits, score, t)
        thresholds = {}
        for target in TARGET_COVERAGES:
            threshold, realized = select_threshold(val_conf, target)
            thresholds[target] = threshold
            val_correct = val_logits.argmax(axis=1) == val_labels
            val_result = selective_metrics(val_conf, val_correct, threshold)
            threshold_rows.append({"seed": args.seed, "checkpoint_sha256": sha, "score": score,
                                   "temperature_source": source, "temperature": t, "target_coverage": target,
                                   "threshold": threshold, "validation_coverage": realized,
                                   "validation_risk": val_result.risk, "validation_count": val_result.count})
        for condition in conditions:
            logits, labels, ids = condition["logits"], condition["labels"], condition["sample_ids"]
            conf = confidence_score(logits, score, t)
            correct = logits.argmax(axis=1) == labels
            errors = (~correct).astype(np.int8)
            base = {"seed": args.seed, "checkpoint_sha256": sha, "dataset": condition["dataset"],
                    "corruption": condition["corruption"], "severity": condition["severity"],
                    "score": score, "temperature_source": source, "temperature": t}
            for target, threshold in thresholds.items():
                result = selective_metrics(conf, correct, threshold)
                selective_rows.append({**base, "target_coverage": target, **result.as_dict()})
            curve = risk_coverage_curve(conf, errors, ids)
            risk80, _ = curve.risk_at(0.80)
            risk90, _ = curve.risk_at(0.90)
            aurc_rows.append({**base, "count": len(labels), "accuracy": float(correct.mean()),
                              "full_coverage_risk": float(errors.mean()), "aurc": curve.aurc,
                              "optimal_aurc": optimal_aurc(errors), "e_aurc": excess_aurc(conf, errors, ids),
                              "prefix_risk_at_80": risk80, "prefix_risk_at_90": risk90})
            label = score if score == "maxlogit" else f"{score}, {source}"
            if condition is clean:
                curves["Clean test"].append((label, curve))
            elif condition is worst:
                curves["Gaussian noise s5"].append((label, curve))

    write_csv(tables / f"selective_thresholds_{tag}.csv", threshold_rows)
    write_csv(tables / f"selective_{tag}.csv", selective_rows)
    write_csv(tables / f"aurc_{tag}.csv", aurc_rows)
    plot_risk_coverage(figures / f"risk_coverage_{tag}.png", curves)

    clean_t1 = next(r for r in val_rows if r["temperature_source"] == "T=1")
    print(f"seed {args.seed}: T = {temperature:.4f} "
          f"(val NLL {record['validation_nll_before']:.4f} -> {record['validation_nll_after']:.4f}, "
          f"val ECE T=1 {clean_t1['ece']:.4f})")
    for r in cal_rows:
        if r["corruption"] == "clean" or r["severity"] == 5:
            print(f"  {r['corruption']:>15} s{r['severity']} {r['temperature_source']:>12}: "
                  f"acc {r['accuracy']:.4f} conf {r['mean_confidence']:.4f} ECE {r['ece']:.4f} NLL {r['nll']:.4f}")
    for r in aurc_rows:
        if r["corruption"] == "clean":
            print(f"  AURC clean {r['score']:>8} {r['temperature_source']:>12}: {r['aurc']:.5f} (E-AURC {r['e_aurc']:.5f})")


if __name__ == "__main__":
    main()
