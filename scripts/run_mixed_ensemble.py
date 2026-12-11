"""Evaluate the V2 mixed stream and probability ensemble from saved logits."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from src.calibration.corruption_calibration import CORRUPTIONS, SEVERITIES
from src.calibration.metrics import expected_calibration_error, probabilities
from src.calibration.temperature_scaling import file_sha256, load_temperature
from src.common.utils import load_logits
from src.ood.metrics import evaluate_scores
from src.selective.risk_coverage import risk_coverage_curve
from src.selective.selective_prediction import SCORES, TEMPERATURE_DEPENDENT, confidence_score
from src.training.train import atomic_write, write_history


SEEDS = (42, 43, 44)
CLEAN_COUNT = 10_000
CORRUPTION_COUNT = CLEAN_COUNT * len(CORRUPTIONS) * len(SEVERITIES)
SVHN_COUNT = 26_032
LABELED_COUNT = CLEAN_COUNT + CORRUPTION_COUNT
TOTAL_COUNT = LABELED_COUNT + SVHN_COUNT
SUMMARY_METRICS = ("clean_accuracy", "clean_ece", "ood_auroc", "mixed_aurc", "risk_at_80", "risk_at_90")


@dataclass(frozen=True)
class Bundle:
    checkpoint_sha256: str
    temperature: float
    logits: np.ndarray
    labels: np.ndarray


def aligned_logits(path, count):
    """Return raw logits and labels in original test ID order."""
    logits, labels, ids = load_logits(path)
    order = np.argsort(ids)
    if not np.array_equal(ids[order], np.arange(count)):
        raise ValueError(f"{path}: expected {count} original test IDs.")
    return logits[order], labels[order]


def load_output(root, inventory, key, relative_path, dataset, count, checkpoint_sha256):
    entry = inventory[key]
    expected = (dataset, "test", count, checkpoint_sha256)
    actual = tuple(entry.get(field) for field in ("dataset", "split", "count", "checkpoint_sha256"))
    if actual != expected:
        raise ValueError(f"{root}: invalid {key} run inventory entry.")
    path = root / relative_path
    if entry.get("npz_sha256") and file_sha256(path) != entry["npz_sha256"]:
        raise ValueError(f"{path}: SHA-256 differs from the run inventory.")
    return aligned_logits(path, count)


def load_bundle(root, checkpoint, seed):
    run = json.loads((root / "run.json").read_text(encoding="utf-8-sig"))
    digest = file_sha256(checkpoint)
    if run["seed"] != seed or run["checkpoint_sha256"] != digest:
        raise ValueError(f"{root}: seed or checkpoint does not match the run manifest.")
    temperature_file = root / "temperature.json"
    temperature = load_temperature(temperature_file, digest, seed=seed)
    validation = json.loads(temperature_file.read_text(encoding="utf-8-sig"))["validation_reference"]
    if validation["count"] != 5_000 or validation["sha256"] != file_sha256(root / "val_logits.npz"):
        raise ValueError(f"{temperature_file}: validation file does not match the temperature reference.")

    inventory = run["output_inventory"]
    clean, clean_labels = load_output(root, inventory, "test", "test_logits.npz", "cifar10", CLEAN_COUNT, digest)
    chunks, label_chunks = [clean], [clean_labels]
    for corruption in CORRUPTIONS:
        for severity in SEVERITIES:
            key = f"{corruption}_s{severity}"
            logits, labels = load_output(
                root, inventory, key, Path("corruptions") / f"{key}.npz", "cifar10c", CLEAN_COUNT, digest
            )
            if not np.array_equal(labels, clean_labels):
                raise ValueError(f"{root}: {key} labels differ from clean CIFAR-10 test labels.")
            chunks.append(logits)
            label_chunks.append(labels)
    svhn_name = PurePosixPath(inventory["svhn"]["path"].replace("\\", "/")).name
    svhn, svhn_labels = load_output(root, inventory, "svhn", svhn_name, "svhn", SVHN_COUNT, digest)
    return Bundle(digest, temperature, np.concatenate([*chunks, svhn]), np.concatenate([*label_chunks, svhn_labels]))


def measure(confidence, predictions, labels, clean_confidence):
    clean_correct = predictions[:CLEAN_COUNT] == labels[:CLEAN_COUNT]
    errors = predictions != labels
    errors[LABELED_COUNT:] = True
    # Each condition occupies its own block of sorted original IDs. These
    # offsets give repeated original IDs a deterministic condition identity.
    curve = risk_coverage_curve(confidence, errors, np.arange(len(labels)))
    risk80, coverage80 = curve.risk_at(0.80)
    risk90, coverage90 = curve.risk_at(0.90)
    ood = evaluate_scores(-confidence[:CLEAN_COUNT], -confidence[LABELED_COUNT:])
    return {
        "clean_accuracy": float(clean_correct.mean()),
        "clean_ece": expected_calibration_error(clean_confidence, clean_correct),
        "ood_auroc": ood.auroc,
        "mixed_aurc": curve.aurc,
        "risk_at_80": risk80,
        "coverage_at_80": coverage80,
        "risk_at_90": risk90,
        "coverage_at_90": coverage90,
        "full_coverage_risk": float(errors.mean()),
    }, curve


def evaluate(bundles):
    labels = bundles[0].labels
    if any(not np.array_equal(bundle.labels, labels) for bundle in bundles[1:]):
        raise ValueError("The aligned clean, corruption, or SVHN labels differ across seeds.")

    composition = {"clean_count": CLEAN_COUNT, "corruption_count": CORRUPTION_COUNT, "svhn_count": SVHN_COUNT}
    proportions = {count.replace("_count", "_fraction"): value / TOTAL_COUNT for count, value in composition.items()}
    common = {"total_count": TOTAL_COUNT, **composition, **proportions}
    ensemble_probabilities = np.zeros(bundles[0].logits.shape, dtype=np.float64)
    rows, curves = [], {}
    for seed, bundle in zip(SEEDS, bundles, strict=True):
        logits, temperature = bundle.logits, bundle.temperature
        ensemble_probabilities += probabilities(logits) / len(SEEDS)
        predictions = logits.argmax(axis=1)
        clean_probabilities = {
            value: probabilities(logits[:CLEAN_COUNT], value).max(axis=1) for value in (1.0, temperature)
        }
        for method in SCORES:
            cases = [("raw", 1.0)]
            if TEMPERATURE_DEPENDENT[method]:
                cases.append(("validation", temperature))
            for source, value in cases:
                scores = confidence_score(logits, method, value)
                metrics, curve = measure(scores, predictions, labels, clean_probabilities[value])
                rows.append({
                    "model": f"seed{seed}", "seed": seed, "checkpoint_sha256": bundle.checkpoint_sha256,
                    "method": method, "temperature_source": source, "temperature": value, **common, **metrics,
                })
                curves[seed, method, source] = curve

    ensemble_confidence = ensemble_probabilities.max(axis=1)
    metrics, curve = measure(
        ensemble_confidence, ensemble_probabilities.argmax(axis=1), labels, ensemble_confidence[:CLEAN_COUNT]
    )
    rows.append({
        "model": "ensemble", "seed": "", "checkpoint_sha256": ";".join(bundle.checkpoint_sha256 for bundle in bundles),
        "method": "msp", "temperature_source": "raw", "temperature": 1.0, **common, **metrics,
    })
    curves["ensemble", "msp", "raw"] = curve
    return rows, curves


def summarize(rows):
    groups = {}
    for row in rows:
        key = ("ensemble" if row["model"] == "ensemble" else "individual", row["method"], row["temperature_source"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (model, method, source), group in groups.items():
        record = {"model": model, "method": method, "temperature_source": source, "models": len(group)}
        for metric in SUMMARY_METRICS:
            values = [row[metric] for row in group]
            record[f"{metric}_mean"] = float(np.mean(values))
            record[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        summary.append(record)
    return summary


def plot_curves(path, curves):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 7), layout="constrained")
    panels = figure.subplots(2, 2).flat
    colors = dict(zip(SCORES, ("#2366a4", "#956013", "#14796a"), strict=True))
    for axis, seed in zip(panels, SEEDS):
        for (model, method, source), curve in curves.items():
            if model != seed:
                continue
            axis.plot(curve.coverage, curve.risk, color=colors[method],
                      linestyle="--" if source == "validation" else "-", label=f"{method} · {source}")
        axis.set_title(f"Seed {seed}")
        axis.legend(fontsize=8)
    axis = figure.axes[-1]
    for model in (*SEEDS, "ensemble"):
        curve = curves[model, "msp", "raw"]
        axis.plot(curve.coverage, curve.risk, label=str(model))
    axis.set_title("Raw MSP ensemble comparison")
    axis.legend(fontsize=8)
    for axis in figure.axes:
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Coverage", ylabel="Risk (accepted errors)")
        axis.grid(alpha=0.2)
    figure.savefig(path, format="png", dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("outputs"), help="Root of per-seed input bundles.")
    parser.add_argument("--seed42-root", type=Path, help="Override the primary bundle location.")
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--result-root", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    bundles = [
        load_bundle(
            (args.seed42_root or args.output_root) if seed == 42 else args.output_root / f"seed{seed}",
            args.checkpoint_root / f"resnet18_seed{seed}.pth", seed,
        )
        for seed in SEEDS
    ]
    rows, curves = evaluate(bundles)
    write_history(args.result_root / "tables" / "mixed_seed_metrics.csv", rows)
    write_history(args.result_root / "tables" / "mixed_seed_summary.csv", summarize(rows))
    atomic_write(args.result_root / "figures" / "mixed_risk_coverage.png", lambda path: plot_curves(path, curves))
    print(f"Evaluated {TOTAL_COUNT:,} examples per model and wrote {len(rows)} rows to {args.result_root}.")


if __name__ == "__main__":
    main()
