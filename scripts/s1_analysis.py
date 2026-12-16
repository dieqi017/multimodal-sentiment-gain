"""复核 S1 full 结果包并生成逐片段、逐视频诊断与图表。"""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

source, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
print("sha256", hashlib.sha256(source.read_bytes()).hexdigest())
with tarfile.open(source) as tar:
    for member in tar:
        if member.isfile():
            target = (out / member.name).resolve()
            if not target.is_relative_to(out.resolve()):
                raise ValueError(f"Unexpected archive path: {member.name}")
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(tar.extractfile(member).read())

for line in (out / "split/SHA256SUMS").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256((out / "split" / name).read_bytes()).hexdigest() == digest
run = out / "run"
cfg = json.loads((run / "inputs.json").read_text())["config"]
assert (
    cfg["dataset"]["manifest_sha256"]
    == hashlib.sha256((out / "split/split_manifest.csv").read_bytes()).hexdigest()
)
manifest = pd.read_csv(out / "split/split_manifest.csv").set_index(
    "sample_id", verify_integrity=True
)
data = pd.read_csv(run / "paired.csv", float_precision="round_trip").set_index(
    "sample_id", verify_integrity=True
)
valid = manifest.query("split == 'valid'").drop(columns="clip_id")
pd.testing.assert_frame_equal(valid.sort_index(), data[valid.columns].sort_index())
assert set(data.seed) == {cfg["seed"]}
summary = json.loads((run / "summary.json").read_text())
plt.rcParams.update(
    {"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False}
)
fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
for kind, color in zip(["paths", "concat"], ["#087e83", "#bc5d23"]):
    curve = pd.read_csv(run / kind / "curve.csv").set_index("epoch")
    s = summary["selection"][kind]
    assert s["best_epoch"] == curve.selection_mae.idxmin()
    np.testing.assert_allclose(s["selection_mae"], curve.selection_mae.min())
    print(
        kind,
        curve.loc[[s["best_epoch"], len(curve)], ["train_mse", "selection_mae"]],
        curve.peak_allocated_mib.max(),
        curve.epoch_seconds.sum(),
        curve.checkpoint_seconds.sum(),
    )
    axes[0, 0].plot(curve.index, curve.selection_mae, label=kind, color=color)
    axes[0, 0].scatter(s["best_epoch"], s["selection_mae"], color=color)
axes[0, 0].legend()
axes[0, 0].set(title="A 早停集选轮 MAE", xlabel="训练轮次")
assert summary["selection"]["paths"]["best_fixed"] == "T"
methods = ["Concat-TAV", "Fixed-T", "Fixed-A", "Fixed-V", "Mean-3", "Oracle"]
for role in ["c_all", "c_main"]:
    d = (data if role == "c_all" else data.query("role=='c_main'")).copy()
    y = d.label.to_numpy()
    p = d[["pred_" + k for k in methods]].to_numpy()
    x = p[:, 1:4]
    e = abs(p - y[:, None])
    np.testing.assert_allclose(e, d[["error_" + k for k in methods]])
    np.testing.assert_allclose(p[:, 4], x.mean(1))
    np.testing.assert_allclose(e[:, 5], e[:, 1:4].min(1))
    stats = pd.DataFrame(summary[role]["metrics"]).set_index("method").loc[methods]
    np.testing.assert_allclose(e.mean(0), stats.mae)
    np.testing.assert_allclose(np.corrcoef(p.T, y)[-1, :6], stats.pearson_label)
    videos, idx = np.unique(d.video_id, return_inverse=True)
    n = len(videos)
    counts = np.bincount(idx)
    draws = np.random.default_rng(cfg["seed"]).integers(n, size=(2000, n))
    print(role, len(d), n, d.filter(like="shares").sum().tolist())
    for a, b in [(1, i) for i in range(6)] + [(4, 5), (3, 5), (4, 3)]:
        g = e[:, a] - e[:, b]
        totals = np.bincount(idx, weights=g)
        ci = np.percentile(totals[draws].sum(1) / counts[draws].sum(1), [2.5, 97.5])
        if a == 1:
            np.testing.assert_allclose(
                ci, stats.iloc[b][["ci_low", "ci_high"]].to_numpy(float), atol=1e-12
            )
        if b == 5 or a == 4:
            print(a, b, g.mean(), ci)
    if role == "c_all":
        continue
    assert not set(videos).intersection(manifest.query("role=='b_gain'").video_id)
    d["span"] = np.ptp(x, axis=1)
    d["margin"] = np.diff(np.sort(e[:, 1:4], axis=1)[:, :2], axis=1).ravel()
    d["outside"] = (y < x.min(1)) | (y > x.max(1))
    for j, k in [(1, "T"), (4, "Mean")]:
        d["gain_" + k] = e[:, j] - e[:, 5]
    for j, k in [(2, "A"), (3, "V")]:
        d["delta_" + k] = e[:, 1] - e[:, j]
        print(
            k,
            "higher than T",
            (p[:, j] > p[:, 1]).sum(),
            "better worse",
            (d["delta_" + k] > 0).sum(),
            (d["delta_" + k] < 0).sum(),
        )
    print(d[["span", "margin", "gain_T", "gain_Mean"]].describe().T.to_string())
    print("outside", d.outside.sum(), "small margin", (d.margin < 0.01).sum())
    print("means", x.mean(0), np.mean(y))
    d["winner"] = d.oracle_paths.where(~d.oracle_paths.str.contains(r"\|"), "tie")
    d["band"] = np.select(
        [y <= -0.6, y < 0, y == 0, y < 0.6], ["强负", "弱负", "中性", "弱正"], default="强正"
    )
    bands = (
        d.groupby("band")[["gain_T", "gain_Mean", "delta_A", "delta_V"]]
        .mean()
        .join(pd.crosstab(d.band, d.winner))
    )
    print(bands.to_string())
    bands.to_csv(out / "bands.csv", encoding="utf-8-sig")
    d.to_csv(out / "clips.csv", encoding="utf-8-sig")
    v = (
        d.groupby("video_id")
        .agg(
            clips=("label", "size"),
            gain=("gain_T", "sum"),
            mean_gain=("gain_T", "mean"),
            vs_mean=("gain_Mean", "mean"),
        )
        .sort_values("gain", ascending=False)
    )
    v.to_csv(out / "videos.csv")
    print(
        "video",
        (v.gain > 0).sum(),
        v.mean_gain.mean(),
        v.gain.head(10).sum() / v.gain.sum(),
        v.clips.head(10).sum(),
        (v.gain.sum() - v.gain.head(10).sum()) / (len(d) - v.clips.head(10).sum()),
    )
    print("clip top51", d.gain_T.nlargest(51).sum() / d.gain_T.sum(), (d.gain_T >= 0.05).sum())
    print("all high/low", (x.min(1) > y).sum(), (x.max(1) < y).sum())
    print("oracle wins T / loses Mean", (d.gain_T > 0).sum(), (d.gain_Mean < 0).sum())
    print("outside share", d.loc[d.outside, "gain_T"].sum() / d.gain_T.sum())
    print("min/max/median", [abs(z - y).mean() for z in (x.min(1), x.max(1), np.median(x, axis=1))])
    axes[0, 1].hist(d.span, bins=30, color="#087e83")
    axes[0, 1].set(title="三路预测最大值与最小值之差", ylabel="片段数")
    axes[1, 0].hist(d.gain_T, bins=30, color="#bc5d23")
    axes[1, 0].set(title="Oracle 相对固定 T 的绝对误差降幅", ylabel="片段数")
    axes[1, 1].plot(np.arange(1, n + 1), v.gain.cumsum() / v.gain.sum(), label="累计收益")
    axes[1, 1].plot(np.arange(1, n + 1), v.clips.cumsum() / len(d), label="累计片段")
    axes[1, 1].legend()
    axes[1, 1].set(title="按视频总收益降序排列", xlabel="视频数", ylabel="累计占比")
for ax in axes.flat:
    ax.grid(axis="y", alpha=0.2)
fig.suptitle("S1 开发诊断  |  seed 42  ·  C_main 509 条  ·  89 个视频")
fig.savefig(out / "diagnostics.png", dpi=160)
