from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import read_csv, write_csv, write_json


EPSILONS = (0.1, 0.05, 0.0)
FIELDS = ("split", "seed", "sample_id", "label", "prediction_t", "prediction_tav",
          "error_t", "error_tav", "delta_add")


def predictions(paths):
    rows = {}
    for path in paths:
        source = read_csv(path)
        if not source:
            raise ValueError(f"empty prediction file: {path}")
        for row in source:
            key = (row["split"], int(row["seed"]), row["sample_id"])
            if key in rows:
                raise ValueError(f"duplicate prediction key: {key}")
            values = (float(row["label"]), float(row["prediction"]))
            if not np.isfinite(values).all() or not -1 <= values[0] <= 1:
                raise ValueError(f"invalid prediction or label: {key}")
            rows[key] = values
    return rows


def pair(text, tav, manifest=None):
    if not text or text.keys() != tav.keys():
        raise ValueError(f"prediction keys differ or are empty: missing in T={len(tav.keys() - text.keys())}, "
                         f"missing in TAV={len(text.keys() - tav.keys())}")
    if manifest is not None:
        expected = {(row["split"], row["sample_id"]): float(row["label"]) for row in manifest}
        by_split = defaultdict(set)
        for split, sample_id in expected:
            by_split[split].add(sample_id)
        observed = defaultdict(set)
        for split, seed, sample_id in text:
            observed[split, seed].add(sample_id)
        for (split, seed), ids in observed.items():
            if ids != by_split[split]:
                raise ValueError(f"incomplete prediction coverage against manifest: {(split, seed)}")
    paired = []
    for (split, seed, sample_id), (label, prediction_t) in sorted(text.items()):
        other_label, prediction_tav = tav[split, seed, sample_id]
        if label != other_label or (manifest is not None and label != expected[split, sample_id]):
            raise ValueError(f"label mismatch: {(split, seed, sample_id)}")
        error_t, error_tav = abs(prediction_t - label), abs(prediction_tav - label)
        paired.append(dict(split=split, seed=seed, sample_id=sample_id, label=label,
                           prediction_t=prediction_t, prediction_tav=prediction_tav,
                           error_t=error_t, error_tav=error_tav, delta_add=error_t - error_tav))
    return paired


def correlation(left, right):
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def summarize(rows):
    label, t, tav, et, ea, delta = (np.asarray([row[field] for row in rows], dtype=np.float64)
                                    for field in ("label", "prediction_t", "prediction_tav",
                                                  "error_t", "error_tav", "delta_add"))
    if not np.isclose(delta.mean(), et.mean() - ea.mean(), rtol=1e-10, atol=1e-12):
        raise ValueError("mean(delta_add) does not equal MAE_T - MAE_TAV")
    threshold = {}
    for epsilon in EPSILONS:
        benefit = int((delta > epsilon).sum())
        harm = int((delta < -epsilon).sum())
        near = len(rows) - benefit - harm
        threshold[str(epsilon)] = {name: {"count": value, "ratio": value / len(rows)}
                                   for name, value in (("benefit", benefit), ("harm", harm), ("near", near))}
    percentiles = (5, 10, 25, 50, 75, 90, 95)
    return dict(n=len(rows), mae_t=float(et.mean()), mae_tav=float(ea.mean()),
                corr_t=correlation(label, t), corr_tav=correlation(label, tav),
                delta_mean=float(delta.mean()), delta_std=float(delta.std()),
                delta_min=float(delta.min()), delta_max=float(delta.max()),
                positive_total=float(delta[delta > 0].sum()), negative_total_abs=float(-delta[delta < 0].sum()),
                percentiles=dict(zip(map(str, percentiles), np.percentile(delta, percentiles).tolist())),
                thresholds=threshold)


def compare(text_paths, tav_paths, output_dir, manifest_path=None):
    manifest = read_csv(manifest_path) if manifest_path else None
    rows = pair(predictions(text_paths), predictions(tav_paths), manifest)
    by_run = defaultdict(list)
    for row in rows:
        by_run[row["split"], row["seed"]].append(row)
    by_split = defaultdict(list)
    runs = []
    for (split, seed), group in by_run.items():
        stats = summarize(group)
        runs.append(dict(split=split, seed=seed, **stats))
        by_split[split].append(stats)
    across_seeds = {}
    for split, stats in by_split.items():
        across_seeds[split] = {"n_seeds": len(stats)}
        for name in ("mae_t", "mae_tav", "corr_t", "corr_tav", "delta_mean"):
            values = [run[name] for run in stats if run[name] is not None]
            across_seeds[split][name] = {"mean": float(np.mean(values)) if values else None,
                                          "std": float(np.std(values)) if values else None}
    summary = dict(runs=runs, across_seeds=across_seeds)
    output = Path(output_dir)
    write_csv(output / "paired.csv", FIELDS, rows)
    write_json(output / "summary.json", summary)
    return summary
