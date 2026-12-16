"""Analyze the frozen S0 test protocol from the three HPC comparison exports."""

import argparse
import csv
import json
import math
import random
from pathlib import Path

import matplotlib
import numpy as np

from s0.compare import summarize
from s0.io import read_csv, write_json

matplotlib.use("Agg")
from matplotlib import pyplot as plt

SEEDS = (42, 2024, 3407)
EPSILONS = (0.1, 0.05, 0.0)
N_TEST = 1034
FIELDS = ("label", "prediction_t", "prediction_tav", "error_t", "error_tav", "delta_add")


def load_inputs(directory):
    mapping = read_csv(directory / "test_video_ids.csv")
    videos = {row["sample_id"]: row["video_id"] for row in mapping}
    if len(mapping) != N_TEST or len(videos) != N_TEST or not all(videos.values()):
        raise ValueError("Expected 1034 unique test clips with source videos")
    by_seed = {seed: {} for seed in SEEDS}
    for row in read_csv(directory / "paired.csv"):
        seed, clip = int(row["seed"]), row["sample_id"]
        if (
            row["split"] != "test"
            or seed not in by_seed
            or clip not in videos
            or clip in by_seed[seed]
        ):
            raise ValueError(f"Unexpected or duplicate pair: {row['split']}, {seed}, {clip}")
        values = dict((field, float(row[field])) for field in FIELDS)
        y, t, tav, et, eav, delta = values.values()
        if not all(map(math.isfinite, values.values())) or not -1 <= y <= 1:
            raise ValueError(f"Non-finite prediction or invalid label: {clip}")
        if not np.allclose(
            [et, eav, delta], [abs(t - y), abs(tav - y), et - eav], rtol=0, atol=1e-12
        ):
            raise ValueError(f"Pair error identity failed: {seed}, {clip}")
        by_seed[seed][clip] = values
    ids = sorted(videos)
    if any(set(rows) != set(ids) for rows in by_seed.values()):
        raise ValueError("Incomplete test prediction coverage")
    values = np.array([[list(by_seed[seed][clip].values()) for clip in ids] for seed in SEEDS])
    if not (values[:, :, 0] == values[0, :, 0]).all():
        raise ValueError("Labels changed across seeds")
    return ids, [videos[clip] for clip in ids], by_seed, values


def verify_summary(reported, calculated, key="runs"):
    if isinstance(calculated, dict):
        for child, value in calculated.items():
            verify_summary(reported[child], value, f"{key}.{child}")
    elif isinstance(calculated, list):
        if len(reported) != len(calculated):
            raise ValueError(f"HPC summary length mismatch for {key}")
        for left, right in zip(reported, calculated):
            verify_summary(left, right, key)
    elif isinstance(calculated, float):
        if not math.isclose(reported, calculated, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"HPC summary numeric mismatch for {key}")
    elif reported != calculated:
        raise ValueError(f"HPC summary mismatch for {key}")


def cluster_intervals(delta, video_ids):
    _, groups = np.unique(video_ids, return_inverse=True)
    counts = np.bincount(groups)
    totals = np.stack([np.bincount(groups, weights=row) for row in delta])
    rng = random.Random(3193685)
    draws = np.array([rng.choices(range(len(counts)), k=len(counts)) for _ in range(2000)])
    means = totals[:, draws].sum(axis=2) / counts[draws].sum(axis=1)
    estimates = np.vstack([means, means.mean(axis=0)])
    return np.quantile(estimates, [0.025, 0.975], axis=1).T.tolist()


def diagnostics(ids, videos, values):
    label = values[0, :, 0]
    delta = values[:, :, 5]
    strata = {"negative": label < -0.2, "near_neutral": abs(label) <= 0.2, "positive": label > 0.2}
    stratified, magnitude, tails = [], {}, {}
    for seed, row, diffs in zip(SEEDS, values, delta):
        for group, mask in strata.items():
            d = diffs[mask]
            hits, harms = int((d > 0.1).sum()), int((d < -0.1).sum())
            n = len(d)
            stratified.append(
                dict(
                    seed=seed,
                    stratum=group,
                    n=n,
                    mae_t=float(row[mask, 3].mean()),
                    mae_tav=float(row[mask, 4].mean()),
                    delta_mean=float(d.mean()),
                    benefit=hits,
                    harm=harms,
                    near=n - hits - harms,
                    benefit_ratio=hits / n,
                    harm_ratio=harms / n,
                    near_ratio=(n - hits - harms) / n,
                )
            )
        magnitude[seed] = {}
        for name, selection in (("benefit", diffs[diffs > 0.1]), ("harm", -diffs[diffs < -0.1])):
            magnitude[seed][name] = dict(
                n=len(selection), mean_abs=float(selection.mean()), total_abs=float(selection.sum())
            )
        k = math.ceil(len(diffs) * 0.01)
        positive = sorted(np.flatnonzero(diffs > 0), key=lambda i: (-diffs[i], ids[i]))[:k]
        negative = sorted(np.flatnonzero(diffs < 0), key=lambda i: (diffs[i], ids[i]))[:k]
        keep = np.ones(len(diffs), dtype=bool)
        keep[positive + negative] = False
        tails[seed] = {"trimmed_delta_mean": float(diffs[keep].mean())}
        for name, indexes, total in (
            ("positive", positive, diffs[diffs > 0].sum()),
            ("negative", negative, -diffs[diffs < 0].sum()),
        ):
            tails[seed][name] = dict(
                n=len(indexes),
                share=float(abs(diffs[indexes]).sum() / total),
                clips=[
                    dict(sample_id=ids[i], video_id=videos[i], delta=float(diffs[i]))
                    for i in indexes
                ],
            )
    overlap = {}
    for eps in EPSILONS:
        benefits = (delta > eps).sum(axis=0)
        harms = (delta < -eps).sum(axis=0)
        overlap[str(eps)] = dict(
            benefit=np.bincount(benefits, minlength=4).tolist(),
            harm=np.bincount(harms, minlength=4).tolist(),
            mixed=int(((benefits > 0) & (harms > 0)).sum()),
            all_near=int(((benefits == 0) & (harms == 0)).sum()),
        )
    eligible = {
        "benefit": delta.min(axis=0) > 0.1,
        "harm": delta.max(axis=0) < -0.1,
        "near": np.abs(delta).max(axis=0) <= 0.1,
    }
    scores = {
        "benefit": -delta.mean(axis=0),
        "harm": delta.mean(axis=0),
        "near": np.abs(delta).max(axis=0),
    }
    cases = {}
    for name, mask in eligible.items():
        indexes = sorted(np.flatnonzero(mask), key=lambda i: (scores[name][i], ids[i]))[:5]
        cases[name] = [
            dict(
                sample_id=ids[i],
                video_id=videos[i],
                label=float(label[i]),
                predictions=values[:, i, 1:3].tolist(),
                delta=delta[:, i].tolist(),
            )
            for i in indexes
        ]
    return stratified, magnitude, tails, overlap, cases


def plot(values, output):
    delta = values[:, :, 5]
    bins = np.linspace(delta.min(), delta.max(), 37)
    colors = ("#2166AC", "#B35806", "#25806E")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), constrained_layout=True)
    max_err = values[:, :, 3:5].max()
    for seed, row, diffs, color in zip(SEEDS, values, delta, colors):
        label = f"Seed {seed}"
        axes[0].hist(diffs, bins=bins, histtype="step", linewidth=1.5, color=color, label=label)
        axes[1].step(
            np.sort(diffs),
            np.arange(1, N_TEST + 1) / N_TEST,
            where="post",
            color=color,
            label=label,
        )
        axes[2].scatter(
            row[:, 3], row[:, 4], color=color, alpha=0.26, s=7, linewidths=0, label=label
        )
    for ax in axes[:2]:
        ax.axvspan(-0.1, 0.1, color="0.92", zorder=0)
        ax.axvline(0, color="0.38", linewidth=0.8, linestyle="--")
        ax.set_xlabel("T-only error minus TAV error")
    axes[0].set(title="A  Gain distribution", ylabel="Clips")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(title="B  Empirical CDF", ylabel="Cumulative proportion", ylim=(0, 1.01))
    axes[2].plot([0, max_err], [0, max_err], color="0.30", linestyle="--", linewidth=0.9)
    axes[2].set(
        title="C  Paired absolute errors",
        xlabel="T-only absolute error",
        ylabel="TAV absolute error",
        xlim=(0, max_err * 1.02),
        ylim=(0, max_err * 1.02),
        aspect="equal",
    )
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "test_gain.png", dpi=300)
    fig.savefig(output / "test_gain.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    ids, videos, by_seed, values = load_inputs(args.inputs)
    reported = json.loads((args.inputs / "summary.json").read_text(encoding="utf-8-sig"))
    runs = [
        dict(split="test", seed=seed, **summarize(list(by_seed[seed].values()))) for seed in SEEDS
    ]
    verify_summary(reported["runs"], runs)
    across = {"n_seeds": len(SEEDS)}
    for key in ("mae_t", "mae_tav", "corr_t", "corr_tav", "delta_mean"):
        column = np.array([r[key] for r in runs])
        across[key] = {"mean": float(column.mean()), "std": float(column.std())}
    verify_summary(reported["across_seeds"]["test"], across, "across_seeds.test")
    strata, magnitude, tails, overlap, cases = diagnostics(ids, videos, values)
    intervals = dict(zip((*SEEDS, "fixed_seed_mean"), cluster_intervals(values[:, :, 5], videos)))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output / "test_diagnostics.json",
        dict(
            seeds=SEEDS,
            n=N_TEST,
            video_count=len(set(videos)),
            runs=runs,
            across=across,
            intervals=intervals,
            overlap=overlap,
            strata=strata,
            magnitude=magnitude,
            tails=tails,
            cases=cases,
        ),
    )
    with (args.output / "test_strata.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(strata[0]))
        writer.writeheader()
        writer.writerows(strata)
    plot(values, args.output)
    print(f"Verified {N_TEST * len(SEEDS)} pairs across {len(set(videos))} videos")


if __name__ == "__main__":
    main()
