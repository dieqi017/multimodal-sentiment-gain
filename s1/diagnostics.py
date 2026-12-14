"""在相同片段上比较六种预测，按源视频做配对重采样。"""
from collections import Counter

import numpy as np

from s0.compare import correlation
from s0.io import write_csv, write_json


METHODS = ("Concat-TAV", "Fixed-T", "Fixed-A", "Fixed-V", "Mean-3", "Oracle")
PATHS = METHODS[1:4]


def paired(rows, paths, concat, seed):
    keys = {r["sample_id"] for r in rows}
    if not keys or len(keys) != len(rows) or keys != paths.keys() or keys != concat.keys():
        raise ValueError("C prediction coverage mismatch")
    result = []
    for row in rows:
        key = row["sample_id"]
        label = float(row["label"])
        values = paths[key]
        errors = np.abs(values - label)
        winners = np.flatnonzero(errors == errors.min())
        predictions = [concat[key].item(), *values, values.mean(), values[winners[0]]]
        if not np.isfinite(predictions).all():
            raise ValueError(f"invalid prediction: {key}")
        record = {field: row[field] for field in (
            "sample_id", "video_id", "split", "role", "shares_a_fit_video",
            "shares_a_early_stop_video", "shares_b_gain_video")}
        record.update(seed=seed, label=label, oracle_paths="|".join(PATHS[i] for i in winners))
        for method, value in zip(METHODS, predictions, strict=True):
            record[f"pred_{method}"] = value
            record[f"error_{method}"] = abs(value - label)
        result.append(record)
    return result


def summarize(rows, fixed, seed):
    predictions = {name: [r[f"pred_{name}"] for r in rows] for name in PATHS}
    matrix = {a: {b: correlation(predictions[a], predictions[b]) for b in PATHS} for a in PATHS}
    errors = np.array([[r[f"error_{m}"] for m in METHODS] for r in rows])
    gains = errors[:, [METHODS.index(fixed)]] - errors
    videos, index = np.unique([r["video_id"] for r in rows], return_inverse=True)
    totals = np.zeros((len(videos), len(METHODS)))
    np.add.at(totals, index, gains)
    counts = np.bincount(index)
    draws = np.random.default_rng(seed).integers(len(videos), size=(2000, len(videos)))
    boot = totals[draws].sum(axis=1) / counts[draws].sum(axis=1, keepdims=True)
    intervals = np.percentile(boot, [2.5, 97.5], axis=0)
    table = []
    labels = [row["label"] for row in rows]
    for i, name in enumerate(METHODS):
        table.append(dict(method=name, mae=float(errors[:, i].mean()),
                          pearson_label=correlation(labels, [row[f"pred_{name}"] for row in rows]),
                          gain_vs_best_fixed=float(gains[:, i].mean()),
                          ci_low=float(intervals[0, i]), ci_high=float(intervals[1, i])))
    return dict(clips=len(rows), videos=len(videos), best_fixed=fixed, metrics=table,
                pearson=matrix, oracle_counts=dict(Counter(r["oracle_paths"] for r in rows)))


def diagnose(run, rows, paths, concat, inputs, selection, timing):
    config = inputs["config"]
    seed = config["seed"]
    records = paired(rows, paths, concat, seed)
    fixed = "Fixed-" + selection["paths"]["best_fixed"]
    main = [row for row in records if row["role"] == config["dataset"]["primary_dev_role"]]
    write_csv(run / "paired.csv", list(records[0]), records)
    summary = dict(profile=inputs["profile"], seed=seed, selection=selection, inference=timing)
    for name, group in (("c_main", main), ("c_all", records)):
        stats = summarize(group, fixed, seed)
        summary[name] = stats
        write_csv(run / f"{name}_mae.csv", list(stats["metrics"][0]), stats["metrics"])
        matrix = [dict(path=path, **values) for path, values in stats["pearson"].items()]
        write_csv(run / f"{name}_pearson.csv", ["path", *PATHS], matrix)
        print(name, stats["clips"], stats["metrics"], flush=True)
    write_json(run / "summary.json", summary)
