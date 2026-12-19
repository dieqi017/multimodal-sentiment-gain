"""Verify the returned B package without reading C."""

import argparse
import json
import tarfile
from pathlib import Path
import numpy as np
import torch
from s0.io import sha256, write_json
from scripts.s2_audit import load_group, require, folds
from scripts.s2_fit import HASHES, EPOCHS, calibration, grid, head

LOCK = "cfd43548ccedca19a9d3831ee19f97b50a94615d4420700b0729f0e5a2642910"
ARCHIVE = "cdaaebae86f58a8b9d60e33b2a4f6664348efe0470890e18c97045723cad61f6"
HEADS = ("M4", "M5", "M7", "M7_mse")


def verify_route(lock, p, o, y):
    searches = {}
    for k in ("M4", "M5", "M6"):
        search = grid(p, o["M4" if k == "M4" else "M5"], y, k == "M6")
        old = lock["parameters"][k]
        require(search["value"] == old["value"], k)
        np.testing.assert_allclose(search["mae"], old["mae"], atol=1e-12, rtol=0)
        for v, score in search["grid"].items():
            np.testing.assert_allclose(score, old["grid"][v], atol=1e-12, rtol=0)
        searches[k] = search
    route = min(("M5", "M6"), key=lambda k: searches[k]["mae"])
    require(lock["R"] == route, "B OOF route mismatch")
    return route


def unpack(archive):
    require(sha256(archive) == ARCHIVE, "unexpected archive")
    with tarfile.open(archive) as tar:
        for member in tar:
            require(
                member.isfile() and Path(member.name).name == member.name,
                "invalid member",
            )
            dst = archive.parent / member.name
            data = tar.extractfile(member).read()
            if not dst.exists():
                dst.write_bytes(data)
            require(dst.read_bytes() == data, "existing file differs")


def verify(data, root):
    torch.set_num_threads(1)
    require(
        sha256(root / "SHA256SUMS")
        == "9a7fd28c68caf711ceaad195da62eb6df3a29c43ac5c0f1ab0c7ecf90f7b7b35",
        "unexpected 3343699 manifest",
    )
    sums = {
        name: h
        for h, name in (
            line.split() for line in (root / "SHA256SUMS").read_text().splitlines()
        )
    }
    expected = {"folds.csv", "lock.json", "lock.sha256", "run.json", "oof.npz"} | {
        k + ".pt" for k in HEADS
    }
    require(sums == {k: sha256(root / k) for k in expected}, "package checksums")
    require(
        sums["lock.json"] == LOCK == (root / "lock.sha256").read_text().split()[0],
        "lock",
    )
    lock = json.loads((root / "lock.json").read_text())
    run = json.loads((root / "run.json").read_text())
    require(
        run["job"] == "3343699"
        and run["commit"] == "cf1561e8f6e5d2e11084b09fb34d4e5bcb43d714",
        "run",
    )
    require(
        lock["inputs"] == HASHES
        and lock["source"] == sha256(Path(__file__).with_name("s2_fit.py")),
        "source",
    )
    for name, h in HASHES.items():
        require(sha256((root if name == "folds.csv" else data) / name) == h, name)
    require(sums["oof.npz"] == lock["oof_sha256"], "OOF hash")
    rows, phi, p, y, d = load_group(data, "B")
    with np.load(root / "oof.npz", allow_pickle=False) as z:
        o = {k: z[k] for k in z.files}
    np.testing.assert_array_equal(o["sample_id"], [r["sample_id"] for r in rows])
    np.testing.assert_array_equal(o["fold"], folds([r["video_id"] for r in rows]))
    for f in range(1, 5):
        test = o["fold"] == f
        a, b = calibration(p[~test], y[~test]).T
        np.testing.assert_allclose(o["calibrated"][test], p[test] * a + b, atol=1e-12)
        np.testing.assert_allclose(
            o["M3"][test], np.tile(d[~test].mean(0), (test.sum(), 1)), atol=1e-12
        )
    np.testing.assert_allclose(calibration(p, y), lock["calibration"], atol=1e-12)
    np.testing.assert_allclose(d.mean(0), lock["mean_delta"])
    np.testing.assert_allclose(np.mean((o["M3"] - d) ** 2), lock["constant_mse"])
    models = {}
    for name in HEADS:
        target = d if name in ("M4", "M5") else (y - p.mean(1))[:, None]
        losses = {}
        for e in EPOCHS:
            diff = o[f"{name}_{e}"] - target
            losses[e] = np.mean(abs(diff) if name == "M7" else diff**2)
            np.testing.assert_allclose(
                losses[e], lock["losses"][name][str(e)], atol=1e-12
            )
        epoch = min(EPOCHS, key=losses.get)
        np.testing.assert_array_equal(o[name], o[f"{name}_{epoch}"])
        ck = torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
        require(
            ck["epoch"] == epoch == lock["epochs"][name] and ck["lock"] == LOCK, name
        )
        x = torch.tensor(p if name == "M4" else phi, dtype=torch.float32)
        torch.testing.assert_close(ck["mean"], x.mean(0), atol=2e-6, rtol=1e-5)
        sd = x.std(0, unbiased=False)
        sd[sd == 0] = 1
        torch.testing.assert_close(ck["scale"], sd)
        model = head(x.shape[1], target.shape[1])
        model.load_state_dict(ck["state"])
        model.eval()
        with torch.no_grad():
            require(torch.isfinite(model((x - ck["mean"]) / ck["scale"])).all(), name)
        models[name] = (model, ck["mean"], ck["scale"])
    require(verify_route(lock, p, o, y) == "M5", "3343699 route")
    return lock, models, o, sums


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    unpack(args.archive)
    root = args.archive.parent
    lock, models, o, sums = verify(args.data, root)
    require(sha256(root / "lock-from-log.json") == LOCK, "log")
    write_json(
        root / "verified.json",
        dict(
            archive=ARCHIVE,
            files=sums,
            epochs=lock["epochs"],
            R=lock["R"],
            n=len(o["sample_id"]),
        ),
    )
    print("S2_VERIFY_OK", len(o["sample_id"]), lock["R"], list(models))
