"""Locked V1 development evaluation. No fitting on C."""

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from s0.io import sha256, write_csv, write_json, read_csv
from scripts.s2_audit import load_group, require, matrix
from scripts.s2_fit import soft
from scripts.s2_verify import verify, LOCK

C_HASH = {
    "C.csv": "d70d65e4be4928632bae5f87b4e93ce306b923b3ae5393ee7485b9a840af1dfd",
    "C.npz": "dd45ef912755e7bfd4c7a970a1fac96d5e83823e0230acbe237e450a84781fc0",
    "summary.json": "ff26ef01cea6a7d1e969678f072b95e2703a10da5016fb34328635c3137efbd8",
}


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else None


def rank(x):
    _, idx, n = np.unique(x, return_inverse=True, return_counts=True)
    return (n.cumsum() - (n + 1) / 2)[idx]


def action(d, threshold):
    return np.where((d[:, 0] != d[:, 1]) & (d.max(1) > threshold), 1 + d.argmax(1), 0)


def outputs(p, y, h, params):
    t, a, v = p.T
    m = p.mean(1)
    r = h["M7"].ravel()
    index = np.arange(len(p))
    acts = {
        k: action(h[k], float(params[k]["value"]) if k != "M3" else 0)
        for k in ("M3", "M4", "M5")
    }
    z = {k: p[index, act] for k, act in acts.items()}
    if float(params["M5"]["value"]) != 0:
        acts["M5_zero"] = action(h["M5"], 0)
        z["M5_zero"] = p[index, acts["M5_zero"]]
    z.update(
        T=t,
        A=a,
        V=v,
        M2=m,
        M6=soft(p, h["M5"], params["M6"]["value"]),
        M7=m + r,
        M8=np.clip(m + r, p.min(1), p.max(1)),
        M9=np.where(r > 0, p.max(1), np.where(r < 0, p.min(1), m)),
        M7_mse=m + h["M7_mse"].ravel(),
        M10=p[index, np.abs(p - y[:, None]).argmin(1)],
    )
    return z, acts


def bootstrap(errors, videos):
    _, idx = np.unique(videos, return_inverse=True)
    count = np.bincount(idx)
    totals = np.stack([np.bincount(idx, weights=col) for col in errors.T], 1)
    draw = np.random.default_rng(42).integers(len(count), size=(2000, len(count)))
    return totals[draw].sum(1) / count[draw].sum(1)[:, None]


def table(y, z, acts, videos=None, *, route="M5"):
    errors = {k: abs(pred - y) for k, pred in z.items()}
    result = {}
    if videos is not None:
        samples = dict(
            zip(z, bootstrap(np.stack(list(errors.values()), 1), videos).T, strict=True)
        )
    for k, e in errors.items():
        g = errors["T"] - e
        changed = acts[k] != 0 if k in acts else z[k] != z["T"]
        bad = g < 0
        row = dict(
            mae=float(e.mean()),
            pearson=corr(z[k], y),
            gain_T=float(g.mean()),
            gain_mean=float((errors["M2"] - e).mean()),
            minus_R=float((e - errors[route]).mean()),
            changed=int(changed.sum()),
            change_rate=float(changed.mean()),
            helped=int((g > 0).sum()),
            hurt=int(bad.sum()),
            harm_rate=float(bad.sum() / changed.sum()) if changed.any() else None,
            harm_size=float(-g[bad].mean()) if bad.any() else None,
        )
        if videos is not None:
            for label, values in {
                "mae": samples[k],
                "minus_R": samples[k] - samples[route],
                "gain_T": samples["T"] - samples[k],
                "gain_mean": samples["M2"] - samples[k],
            }.items():
                row[label + "_ci"] = np.quantile(values, [0.025, 0.975]).tolist()
        result[k] = row
    return result


def decision(t):
    r = t["M5"]
    ok = (
        r["gain_mean"] >= 0.005
        and r["gain_mean_ci"][0] > 0
        and all(t[k]["minus_R"] >= 0 for k in ("M8", "M9"))
    )
    return "V1" if ok else "V2-C"


def curve(ids, y, score, pred, base, changed):
    order = np.lexsort((ids, -score))
    gain = abs(y - base) - abs(y - pred)

    def cumulative(v):
        return np.r_[0, v[order].cumsum()]

    changes = cumulative(changed)
    losses = cumulative(gain < 0)
    harm = cumulative(np.maximum(-gain, 0))
    net = cumulative(gain) / len(y)
    mae = abs(y - base).mean() - net
    for k in range(len(y) + 1):
        yield [
            k,
            k / len(y),
            changes[k] / len(y),
            mae[k],
            net[k],
            losses[k] / changes[k] if changes[k] else "N/A",
            harm[k] / losses[k] if losses[k] else "N/A",
        ]


def curves(ids, y, p, h, z):
    for k in ("M4", "M5", "M6", "M7", "M8", "M9"):
        d = h["M4" if k == "M4" else "M5"]
        score = d.max(1) if k in ("M4", "M5", "M6") else abs(h["M7"].ravel())
        forced = action(d, -np.inf)
        hard = k in ("M4", "M5")
        pred = p[np.arange(len(y)), forced] if hard else z[k]
        for ref in ["T"] if hard else ["T", "M2"]:
            changed = forced != 0 if hard else pred != z[ref]
            for row in curve(ids, y, score, pred, z[ref], changed):
                yield [k, ref, *row]
    for k in ("M4", "M5"):
        for i, name in enumerate(("A", "V")):
            for row in curve(
                ids, y, h[k][:, i], z[name], z["T"], np.ones(len(y), bool)
            ):
                yield [k + "_" + name, "T", *row]


def diagnostics(ids, y, p, h, d, z, acts, *, route="M5", params=None):
    metrics = {}
    for k in ("M3", "M4", "M5"):
        for i, name in enumerate(("A", "V")):
            x = h[k][:, i]
            true = d[:, i]
            bins = np.array_split(np.lexsort((ids, x)), 5)
            metrics[k + "_" + name] = dict(
                mse=float(np.mean((true - x) ** 2)),
                spearman=corr(rank(x), rank(true)),
                quantiles=np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                bins=[
                    [len(b), float(x[b].mean()), float(true[b].mean())] for b in bins
                ],
            )
    for label, q in (("raw", p), ("calibrated", h["calibrated"])):
        e = abs(q - y[:, None])
        if route == "M6":
            prediction = soft(q, h["M5"], params["M6"]["value"])
        else:
            prediction = q[np.arange(len(y)), acts[route]]
        metrics[label] = dict(
            corr=np.corrcoef(q.T).tolist(),
            span=float(np.ptp(q, axis=1).mean()),
            oracle_gain=float((abs(q.mean(1) - y) - e.min(1)).mean()),
            mean_mae=float(abs(q.mean(1) - y).mean()),
            R_mae=float(abs(prediction - y).mean()),
        )
    if route == "M5":
        metrics["actions_R"] = np.bincount(acts[route], minlength=3).tolist()
    else:
        metrics["coverage_R"] = 1.0
    return metrics


def null_checks(y, p, videos, labels):
    m = p.mean(1)
    r = y - m
    offsets = p - m[:, None]
    _, idx = np.unique(videos, return_inverse=True)
    rng = np.random.default_rng(42)

    def gain(z):
        return (abs(r) - abs(r[:, None] - z).min(1)).mean()

    actual = gain(offsets)
    stats = {
        "actual": float(actual),
        "annotation_diff_corr": [
            corr(p[:, i] - p[:, j], labels[:, i] - labels[:, j])
            for i, j in [(1, 0), (2, 0), (1, 2)]
        ],
    }
    for k, draw in {
        "clip_flip": lambda: offsets * rng.choice([-1, 1], (len(y), 1)),
        "shuffle": lambda: rng.permutation(offsets),
        "video_flip": lambda: offsets * rng.choice([-1, 1], (idx.max() + 1, 1))[idx],
    }.items():
        values = np.array([gain(draw()) for _ in range(10000)])
        stats[k] = dict(
            mean=float(values.mean()),
            interval=np.quantile(values, [0.025, 0.975]).tolist(),
            p=float((1 + (values >= actual).sum()) / 10001),
        )
    return stats


def compare_v2c(rows, y, z, route, reference):
    """V2-C 与 3343756 配对，只在 C_main 上执行预定分流。"""
    old = {r["sample_id"]: r for r in reference if r["role"] == "c_main"}
    ids = [r["sample_id"] for r in rows]
    require(len(old) == sum(r["role"] == "c_main" for r in reference)
            and len(ids) == len(old) and set(ids) == old.keys(), "V1/V2-C IDs")
    paired = [old[key] for key in ids]
    videos = np.array([r["video_id"] for r in rows])
    np.testing.assert_array_equal(videos, [r["video_id"] for r in paired])
    np.testing.assert_array_equal(y, [float(r["y"]) for r in paired])
    mean1, r1 = np.abs(matrix(paired, ["M2", "M5"]) - y[:, None]).T
    r2 = abs(z[route] - y)
    gain = abs(z["M2"] - y) - r2
    diff = dict(G2=gain, H=r1-r2, J=mean1-r2, G2_minus_G1=gain-(mean1-r1),
                D8=abs(z["M8"] - y)-r2, D9=abs(z["M9"] - y)-r2)
    draws = bootstrap(np.column_stack(list(diff.values())), videos)
    scores = {k: float(v.mean()) for k, v in diff.items()}
    intervals = {k: np.quantile(col, [0.025, 0.975]).tolist()
                 for k, col in zip(diff, draws.T, strict=True)}
    outcome = "diagnose"
    if (scores["G2"] >= 0.005 and scores["H"] > 0 and scores["J"] > 0
            and scores["D8"] >= 0 and scores["D9"] >= 0):
        outcome = "repeat_seeds" if intervals["G2"][0] > 0 else "exploratory_repeat"
    return dict(R=route, differences=scores, ci=intervals, next=outcome)


def evaluate(rows, y, p, d, h, params, labels, out, *, route="M5", v1_predictions=None):
    require(route in ("M5", "M6"), "unknown route")
    if v1_predictions is None:
        require(route == "M5" and params["M5"]["value"] == 0, "V1 route or threshold")
    else:
        require(sha256(v1_predictions) ==
                "e21983deded7c8501a69ee0fdd687b68fd2c051ae7a8eaeff183b986e210bd0f",
                "3343756 predictions")
    ids = np.array([r["sample_id"] for r in rows])
    vids = np.array([r["video_id"] for r in rows])
    main = np.array([r["role"] == "c_main" for r in rows])
    require(
        main.sum() == 509 and len(set(vids[main])) == 89 and (~main).sum() == 138,
        "C groups",
    )
    z, acts = outputs(p, y, h, params)
    z["M0"] = matrix(rows, ["p_concat"])[:, 0]
    cols = dict(
        sample_id=ids, video_id=vids, role=np.array([r["role"] for r in rows]), y=y, **z
    )
    cols.update({"action_" + k: v for k, v in acts.items()})
    for k, v in h.items():
        for j, x in enumerate(v.T):
            cols[f"{k}_head_{j}"] = x
    require(
        all(np.isfinite(v).all() for v in cols.values() if v.dtype.kind != "U"),
        "nonfinite outputs",
    )

    def save(name, fields, values):
        write_csv(
            out / name, fields, (dict(zip(fields, row, strict=True)) for row in values)
        )

    save("predictions.csv", list(cols), zip(*cols.values(), strict=True))
    groups = {"main": main, "overlap": ~main, "all": np.ones(len(y), bool)}
    conflict = np.max(abs(labels[:, 1:] - labels[:, :1]), 1) >= 0.6 - 1e-9
    high = p.min(1) > y
    low = p.max(1) < y
    for k, mask in {
        "high": high,
        "low": low,
        "other": ~(high | low),
        "conflict": conflict,
        "nonconflict": ~conflict,
    }.items():
        groups[k] = main & mask
    report = {}
    for k, mask in groups.items():
        if not mask.any():
            continue
        zz = {key: v[mask] for key, v in z.items()}
        aa = {key: v[mask] for key, v in acts.items()}
        hh = {key: v[mask] for key, v in h.items()}
        report[k] = dict(
            n=int(mask.sum()),
            metrics=table(y[mask], zz, aa, vids[mask] if k == "main" else None, route=route),
        )
        if k in ("main", "overlap", "all"):
            report[k]["diagnostics"] = diagnostics(
                ids[mask], y[mask], p[mask], hh, d[mask], zz, aa, route=route, params=params
            )
            save(
                k + "_curves.csv",
                [
                    "method",
                    "base",
                    "k",
                    "coverage",
                    "change_rate",
                    "mae",
                    "net_gain",
                    "harm_rate",
                    "harm_size",
                ],
                curves(ids[mask], y[mask], p[mask], hh, zz),
            )
    if v1_predictions is None:
        report["next"] = decision(report["main"]["metrics"])
    else:
        report["comparison"] = compare_v2c(
            [r for r in rows if r["role"] == "c_main"], y[main],
            {key: pred[main] for key, pred in z.items()}, route, read_csv(v1_predictions))
        report["next"] = report["comparison"]["next"]
    report["null"] = null_checks(y[main], p[main], vids[main], labels[main])
    return report


def run(data, fit, meta, out):
    lock, models, o, sums = verify(data, fit)
    for k, digest in C_HASH.items():
        require(sha256(data / k) == digest, k)
    export = json.loads((data / "summary.json").read_text())
    require(sha256(meta) == export["inputs"]["meta_sha256"], "meta")
    rows, phi, p, y, d = load_group(data, "C")
    valid = {
        r["video_id"].strip() + "/" + r["clip_id"].strip(): r
        for r in read_csv(meta)
        if r["mode"] == "valid"
    }
    labels = matrix(
        [valid[r["sample_id"]] for r in rows], ["label_T", "label_A", "label_V"]
    )
    require(np.isfinite(labels).all(), "labels")
    params = lock["parameters"]
    require(params["M5"]["value"] == 0, "expected zero threshold")
    out.mkdir(parents=True, exist_ok=False)
    h = {}
    timing = {}
    with torch.no_grad():
        for k, (model, mean, scale) in models.items():
            start = time.perf_counter()
            x = torch.tensor(p if k == "M4" else phi, dtype=torch.float32)
            h[k] = model((x - mean) / scale).numpy().astype(float)
            timing[k] = time.perf_counter() - start
    h["M3"] = np.tile(lock["mean_delta"], (len(y), 1))
    a, b = np.asarray(lock["calibration"]).T
    h["calibrated"] = p * a + b
    report = evaluate(rows, y, p, d, h, params, labels, out, route=lock["R"])
    br, _, bp, by, bd = load_group(data, "B")
    bz, ba = outputs(bp, by, o, params)
    report["B_oof"] = dict(
        metrics=table(by, bz, ba, route=lock["R"]),
        diagnostics=diagnostics(
            np.array([r["sample_id"] for r in br]), by, bp, o, bd, bz, ba,
            route=lock["R"], params=params
        ),
    )
    report.update(
        job=os.environ["SLURM_JOB_ID"],
        commit=os.environ["S3_COMMIT"],
        lock=LOCK,
        inputs=sums,
        export_seconds=export["seconds"],
        fit=json.loads((fit / "run.json").read_text()),
        cached_head_seconds=timing,
    )
    write_json(out / "report.json", report)
    files = sorted(out.iterdir())
    (out / "SHA256SUMS").write_bytes(
        "".join(f"{sha256(f)}  {f.name}\n" for f in files).encode()
    )
    for k, v in report["main"]["metrics"].items():
        print(k, v["mae"], v["minus_R"], v["minus_R_ci"])
    print("S3_OK", report["next"], report["main"]["metrics"]["M5"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("data", "fit", "meta", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
