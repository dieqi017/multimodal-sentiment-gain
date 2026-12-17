"""B-only cross-validation, selection and final refit for export 3342210."""

import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scripts.s2_audit import freeze, load_group, require
from s0.io import sha256, write_json

HASHES = {
    "B.csv": "f1494b1b890394072ef093216d5ae0ec6e948407c8ea0a265d66d3a9573a110d",
    "B.npz": "0e63ead69870012e23973e0a231cb98d3cdd39e700ae41445f00fa7f05aa721d",
    "folds.csv": "ce485b66bb3d83d9fe19eed5b3663c8cd8e4a3831331480e26c6be77c1f4b276",
}
EPOCHS = (10, 30, 60)
ETA = (0, 0.002, 0.005, 0.01, 0.02, 0.05, float("inf"))
TAU = (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def head(width, n):
    return nn.Sequential(
        nn.Linear(width, 32), nn.GELU(), nn.Dropout(0.1), nn.Linear(32, n)
    )


def fit(x, target, train, test, epochs, l1=False):
    torch.manual_seed(42)
    x = torch.tensor(x, dtype=torch.float32)
    y = torch.tensor(target, dtype=torch.float32)
    mean = x[train].mean(0)
    scale = x[train].std(0, unbiased=False)
    scale[scale == 0] = 1
    x = (x - mean) / scale
    model = head(x.shape[1], y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss = nn.L1Loss() if l1 else nn.MSELoss()
    estimates = {}
    index = torch.tensor(train)
    for epoch in range(1, max(epochs) + 1):
        model.train()
        for batch in index[torch.randperm(len(index))].split(32):
            opt.zero_grad()
            loss(model(x[batch]), y[batch]).backward()
            opt.step()
        if epoch in epochs:
            model.eval()
            with torch.no_grad():
                estimates[epoch] = model(x[test]).numpy()
                require(np.isfinite(estimates[epoch]).all(), "nonfinite predictions")
    return estimates, dict(mean=mean, scale=scale, state=model.state_dict())


def calibration(p, y):
    params = []
    for col in p.T:
        if np.ptp(col) == 0:
            params.append([0.0, y.mean()])
        else:
            params.append(
                np.linalg.lstsq(np.column_stack((col, np.ones(len(y)))), y, rcond=None)[
                    0
                ]
            )
    return np.asarray(params)


def hard(p, d, eta):
    use = (d.max(1) > eta) & (d[:, 0] != d[:, 1])
    return p[np.arange(len(p)), np.where(use, 1 + d.argmax(1), 0)]


def soft(p, d, tau):
    logits = np.column_stack((np.zeros(len(p)), d)) / tau
    w = np.exp(logits - logits.max(1, keepdims=True))
    return (p * (w / w.sum(1, keepdims=True))).sum(1)


def grid(p, d, y, soft_mode=False):
    func, values = (soft, TAU) if soft_mode else (hard, ETA)
    scores = {k: float(np.abs(func(p, d, k) - y).mean()) for k in values}
    best = min(values, key=lambda k: (scores[k], -k))
    return dict(
        value=best if np.isfinite(best) else "inf",
        mae=scores[best],
        grid={str(k): v for k, v in scores.items()},
    )


def execute(root, out):
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in ("B.csv", "B.npz"):
        require(sha256(root / name) == HASHES[name], name)
    rows, phi, p, y, d = load_group(root, "B")
    out.mkdir(parents=True, exist_ok=False)
    fold = freeze(out, rows)
    require(sha256(out / "folds.csv") == HASHES["folds.csv"], "fold digest")
    residual = (y - p.mean(1))[:, None]
    tasks = {
        "M4": (p, d),
        "M5": (phi, d),
        "M7": (phi, residual),
        "M7_mse": (phi, residual),
    }
    oof = dict(
        sample_id=np.array([r["sample_id"] for r in rows]),
        fold=fold,
        M3=np.full_like(d, np.nan),
        calibrated=np.full_like(p, np.nan),
    )
    losses = {}
    selected = {}
    for name, (x, target) in tasks.items():
        estimates = {e: np.full_like(target, np.nan) for e in EPOCHS}
        for f in range(1, 5):
            train, test = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
            if name == "M4":
                oof["M3"][test] = d[train].mean(0)
                a, b = calibration(p[train], y[train]).T
                oof["calibrated"][test] = p[test] * a + b
            preds, _ = fit(x, target, train, test, EPOCHS, name == "M7")
            for e in EPOCHS:
                estimates[e][test] = preds[e]
        losses[name] = {}
        for e, z in estimates.items():
            require(np.isfinite(z).all(), "missing OOF")
            losses[name][e] = float(
                np.mean(abs(z - target) if name == "M7" else (z - target) ** 2)
            )
            oof[f"{name}_{e}"] = z
        selected[name] = min(EPOCHS, key=losses[name].get)
        oof[name] = estimates[selected[name]]
    params = {
        "M4": grid(p, oof["M4"], y),
        "M5": grid(p, oof["M5"], y),
        "M6": grid(p, oof["M5"], y, True),
    }
    route = min(("M5", "M6"), key=lambda k: params[k]["mae"])
    np.savez_compressed(out / "oof.npz", **oof)
    lock = dict(
        inputs=HASHES,
        epochs=selected,
        losses=losses,
        parameters=params,
        R=route,
        constant_mse=float(np.mean((oof["M3"] - d) ** 2)),
        calibration=calibration(p, y).tolist(),
        mean_delta=d.mean(0).tolist(),
        oof_sha256=sha256(out / "oof.npz"),
        seed=42,
        source=sha256(__file__),
    )
    write_json(out / "lock.json", lock)
    digest = sha256(out / "lock.json")
    (out / "lock.sha256").write_text(
        digest + "  lock.json\n", encoding="ascii", newline="\n"
    )
    all_rows = np.arange(len(y))
    for name, (x, target) in tasks.items():
        epoch = selected[name]
        pred, state = fit(x, target, all_rows, all_rows, [epoch], name == "M7")
        path = out / f"{name}.pt"
        torch.save(dict(**state, epoch=epoch, lock=digest), path)
        check = torch.load(path, weights_only=True, map_location="cpu")
        model = head(x.shape[1], target.shape[1])
        model.load_state_dict(check["state"])
        model.eval()
        with torch.no_grad():
            actual = model(
                (torch.tensor(x, dtype=torch.float32) - check["mean"]) / check["scale"]
            )
        np.testing.assert_array_equal(actual.numpy(), pred[epoch])
    write_json(
        out / "run.json",
        dict(
            job=os.getenv("SLURM_JOB_ID"),
            commit=os.getenv("S2_COMMIT"),
            seconds=time.perf_counter() - start,
            torch=str(torch.__version__),
            numpy=np.__version__,
            threads=1,
        ),
    )
    sums = "".join(f"{sha256(path)}  {path.name}\n" for path in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_bytes(sums.encode())
    print("S2_B_OK", digest, route, selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    execute(**vars(parser.parse_args()))
