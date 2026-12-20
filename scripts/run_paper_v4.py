"""Run from the archive root with python -m scripts.run_paper_v4."""
import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src import paper_v4 as metrics

CONDITIONS = ["test"] + [f"{name}_s{i}" for name in ("fog", "gaussian_noise", "motion_blur")
                         for i in range(1, 6)]
SEEDS = (42, 43, 44)
SIZE = 10000
OOD = 26032
RANK = "aurc excess_aurc risk80 risk90"
DETECTION = "auroc aupr_out fpr_at_95_ood_recall"


def bundle_directory(root, seed):
    """Prefer a per-seed bundle, then the seed-42 handoff or original training layout."""
    directory = root / f"seed{seed}"
    if seed == 42 and not (directory / "run.json").is_file():
        handoff = root / "day4-handoff" / "seed42"
        directory = handoff if (handoff / "run.json").is_file() else root
    return directory


def load_bundle(root, seed):
    directory = bundle_directory(root, seed)
    manifest = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    fit = json.loads((directory / "temperature.json").read_text(encoding="utf-8"))
    checkpoint = manifest["checkpoint_sha256"]
    if (seed != manifest["seed"] or seed != fit["seed"]
            or checkpoint != fit["checkpoint_sha256"]
            or not np.isfinite(fit["temperature"]) or fit["temperature"] <= 0):
        raise ValueError(f"Seed or calibration mismatch for {directory}")
    logits, labels, identities, hashes = [], [], [], []
    for key in ["val", *CONDITIONS, "svhn"]:
        item = manifest["output_inventory"][key]
        subdir = directory / "corruptions" if key in CONDITIONS[1:] else directory
        path = subdir / Path(item["path"].replace(chr(92), "/")).name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (item.get("npz_sha256", digest) != digest or item["checkpoint_sha256"] != checkpoint
                or (key == "val" and digest != fit["validation_reference"]["sha256"])):
            raise ValueError(f"Invalid checkpoint or file hash for {path}")
        count = {"val": 5000, "svhn": OOD}.get(key, SIZE)
        with np.load(path, allow_pickle=False) as data:
            ids = data["sample_ids"]
            order = np.argsort(ids)
            x, y = data["logits"][order].astype(float), data["labels"][order]
            if (item["count"] != count or x.shape != (count, 10) or y.shape != (count,)
                    or not np.isfinite(x).all() or len(np.unique(ids)) != count
                    or (key != "val" and not np.array_equal(ids[order], np.arange(count)))
                    or (key in CONDITIONS[1:] and not np.array_equal(y, labels[1]))):
                raise ValueError(f"Invalid data or sample alignment in {path}")
            logits.append(x)
            labels.append(y)
            identities.append(ids[order])
            hashes.append((seed, key, path.name, digest))
    return np.vstack(logits), np.concatenate(labels), np.concatenate(identities), fit, hashes


def evaluate(root, tables, clean_draws, mixed_draws, workers):
    reference = None
    probabilities = []
    jobs = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for seed in SEEDS:
            print(f"Checking seed {seed} and evaluating scores", flush=True)
            z, y, ids, fit, hashes = load_bundle(root, seed)
            tables["inputs"].extend(hashes)
            if reference is None:
                reference = (y, ids)
            if not np.array_equal(y, reference[0]) or not np.array_equal(ids, reference[1]):
                raise ValueError(f"Seed {seed} has inconsistent labels or sample IDs")
            t = fit["temperature"]
            p, energy = metrics.probabilities(z, 1.)
            q, fitted = metrics.probabilities(z, t)
            nll = metrics.calibration(q[:5000], y[:5000])[3]
            if not np.isclose(nll, fit["validation_nll_after"], atol=1e-8, rtol=0):
                raise ValueError(f"Invalid validation NLL for seed {seed}")
            tables["validation"].append((seed, t, nll))
            conf = np.array([p.max(1), q.max(1), z.max(1), energy, fitted])
            val, scores = conf[:, :5000], conf[:, 5000:]
            labels = y[5000:]
            errors = z[5000:].argmax(1) != labels
            errors[-OOD:] = True
            probabilities.append(p[5000:])
            for j, name in enumerate(CONDITIONS):
                part = slice(j * SIZE, (j + 1) * SIZE)
                for mode, prob in zip(("raw", "fitted"), (p, q)):
                    row = metrics.calibration(prob[5000:][part], labels[part])
                    tables["calibration"].append((seed, name, mode, *row))
            clean, mixed = [], []
            for i, (name, score) in enumerate(zip(metrics.SCORES, scores)):
                pairs = []
                cutoff = metrics.threshold(val[i], 90)
                for j, condition in enumerate(CONDITIONS):
                    part = slice(j * SIZE, (j + 1) * SIZE)
                    row = metrics.ranking(score[part], errors[part])
                    tables["ranking"].append((seed, condition, name, *row))
                    if j == 0:
                        clean.append(row[0])
                    if i < 2:
                        pairs.append(metrics.frozen(score[part], errors[part], cutoff))
                        tables["frozen"].append((seed, condition, name, cutoff, *pairs[-1]))
                if pairs:
                    tables["spearman"].append((seed, name, metrics.correlation(pairs)))
                detection = metrics.ood(score[:SIZE], score[-OOD:])
                tables["ood"].append((seed, name, *detection))
                for target in metrics.TARGETS:
                    limit = metrics.threshold(val[i], target)
                    rate = (score[-OOD:] >= limit).mean()
                    tables["acceptance"].append((seed, name, target, rate))
                row = metrics.ranking(score, errors)
                mixed.append(row[0])
                tables["mixed"].append((seed, name, detection[0], *row))
                values = metrics.weighted_aurc(score, errors, [SIZE, 15 * SIZE, OOD])
                for weights, value in zip(metrics.GRID, values):
                    tables["mixtures"].append((seed, *[x * 10 for x in weights], name, value))
            for full, observed, n in [(False, clean, clean_draws), (True, mixed, mixed_draws)]:
                part = slice(None) if full else slice(SIZE)
                task = pool.submit(metrics.bootstrap, scores[:, part], errors[part], n, full)
                jobs.append((seed, "mixed" if full else "clean", n, observed, task))

        ensemble = np.mean(probabilities, axis=0)
        errors = ensemble.argmax(1) != labels
        errors[-OOD:] = True
        score = ensemble.max(1)
        tables["ensemble"].append((1 - errors[:SIZE].mean(), *metrics.ood(score[:SIZE], score[-OOD:]),
                                   *metrics.ranking(score, errors)))
        for seed, stream, n, observed, task in jobs:
            for i, interval in zip((0, 3), task.result()):
                delta = observed[i + 1] - observed[i]
                tables["bootstrap"].append((seed, stream, metrics.SCORES[i], n, delta, *interval))
            print(f"Completed {stream} bootstrap for seed {seed} ({n} draws)", flush=True)


SCHEMA = {
    "inputs": "seed condition filename sha256",
    "validation": "seed temperature fitted_nll",
    "calibration": "seed condition mode accuracy confidence ece nll brier",
    "ranking": f"seed condition score {RANK}",
    "ood": f"seed score {DETECTION}",
    "acceptance": "seed score target_pct svhn_accepted",
    "frozen": "seed condition score threshold coverage risk",
    "spearman": "seed score rho",
    "mixed": f"seed score auroc {RANK}",
    "ensemble": f"clean_accuracy {DETECTION} {RANK}",
    "mixtures": "seed clean_pct corrupt_pct svhn_pct score aurc",
    "bootstrap": "seed stream score draws delta_aurc low95 high95",
}


def save(tables, out):
    out.mkdir(parents=True, exist_ok=True)
    for name, fields in SCHEMA.items():
        frame = pd.DataFrame(tables[name], columns=fields.split())
        frame.to_csv(out / f"{name}.csv", index=False)
        if name in ("inputs", "ensemble", "bootstrap"):
            continue
        keys = [k for k in frame if k in ("condition", "mode", "score") or k.endswith("_pct")]
        data = frame.drop(columns="seed")
        if keys:
            summary = data.groupby(keys, sort=False).agg(["mean", "std"])
            summary.columns = ["_".join(c) for c in summary.columns]
            summary = summary.reset_index()
        else:
            summary = data.agg(["mean", "std"]).rename_axis("statistic").reset_index()
        summary.to_csv(out / f"{name}_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--out", type=Path, default=Path("results/reproduction_v4"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--clean-draws", type=int, default=1000)
    parser.add_argument("--mixed-draws", type=int, default=6000)
    args = parser.parse_args()
    if min(args.clean_draws, args.mixed_draws, args.workers) < 1:
        parser.error("draw counts and workers must be positive")
    tables = defaultdict(list)
    evaluate(args.outputs, tables, args.clean_draws, args.mixed_draws, args.workers)
    save(tables, args.out)


if __name__ == "__main__":
    main()
