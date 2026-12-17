"""Audit the seed-42 export and freeze the video folds."""

import argparse
import json
import tarfile
from collections import Counter
from pathlib import Path
import numpy as np
from s0.io import read_csv, write_csv, write_json, sha256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def folds(videos):
    counts = Counter(videos)
    require(len(counts) == 32, "expected 32 B videos")
    loads, sizes, mapping = [0] * 4, [0] * 4, {}
    for v in sorted(counts, key=lambda k: (-counts[k], k)):
        i = min((j for j in range(4) if sizes[j] < 8), key=lambda j: (loads[j], j))
        mapping[v] = i + 1
        sizes[i] += 1
        loads[i] += counts[v]
    return np.array([mapping[v] for v in videos])


def matrix(rows, columns):
    return np.array([[float(r[k]) for k in columns] for r in rows])


def load_group(root, group):
    rows = read_csv(root / f"{group}.csv")
    ids = [r["sample_id"] for r in rows]
    n = {"B": 515, "C": 647}[group]
    with np.load(root / f"{group}.npz", allow_pickle=False) as z:
        phi = z["phi"]
        require(
            len(set(ids)) == len(ids) == n and z["sample_id"].tolist() == ids,
            "ID mismatch",
        )
    require(
        phi.shape == (n, 384) and phi.dtype == np.float32 and np.isfinite(phi).all(),
        "phi",
    )
    p = matrix(rows, ["p_T", "p_A", "p_V"])
    y = matrix(rows, ["y"])[:, 0]
    err = np.abs(p - y[:, None])
    m = p.mean(1)
    delta = err[:, :1] - err[:, 1:]
    calculated = np.column_stack((err, delta, m, y - m))
    require(np.isfinite(calculated).all() and np.all(np.abs(y) <= 1), "invalid numbers")
    stored = matrix(rows, ["e_T", "e_A", "e_V", "delta_A", "delta_V", "m", "r"])
    np.testing.assert_allclose(calculated, stored, atol=1e-12, rtol=0)
    return rows, phi, p, y, delta


def freeze(root, rows):
    ids = folds([r["video_id"] for r in rows])
    write_csv(
        root / "folds.csv",
        ["sample_id", "video_id", "fold"],
        [
            dict(sample_id=r["sample_id"], video_id=r["video_id"], fold=int(i))
            for r, i in zip(rows, ids, strict=True)
        ],
    )
    return ids


def audit(archive, split, meta, s1):
    root = archive.parent
    files = {"B.csv", "C.csv", "B.npz", "C.npz", "summary.json"}
    with tarfile.open(archive) as tar:
        require(
            len(tar.getmembers()) == 6
            and set(tar.getnames()) == files | {"SHA256SUMS"},
            "members",
        )
        for member in tar:
            require(member.isfile() and member.size < 10000000, "bad member")
            data = tar.extractfile(member).read()
            path = root / member.name
            if not path.exists():
                path.write_bytes(data)
            require(path.read_bytes() == data, "conflicting archive")
    hashes = {
        name: h
        for h, name in (
            line.split() for line in (root / "SHA256SUMS").read_text().splitlines()
        )
    }
    require(hashes == {name: sha256(root / name) for name in files}, "hash mismatch")
    info = json.loads((root / "summary.json").read_text())
    require(
        str(info["job"]) == "3342210"
        and info["s1_job"] == 3339855
        and info["epochs"] == {"paths": 20, "concat": 10},
        "job",
    )
    require(
        info["inputs"] == json.loads((s1 / "inputs.json").read_text())
        and info["inputs_sha256"] == sha256(s1 / "inputs.json")
        and info["paired_sha256"] == sha256(s1 / "paired.csv")
        and info["exporter_sha256"] == sha256(Path(__file__).with_name("s2_export.py")),
        "provenance",
    )
    require(
        info["inputs"]["config"]["dataset"]["manifest_sha256"] == sha256(split)
        and info["inputs"]["meta_sha256"] == sha256(meta),
        "dataset",
    )
    labels = {
        r["video_id"].strip() + "/" + r["clip_id"].strip(): float(r["label"])
        for r in read_csv(meta)
        if r["mode"] in ("train", "valid")
    }
    ref = {r["sample_id"]: r for r in read_csv(s1 / "paired.csv")}
    report = dict(archive=sha256(archive), hashes=hashes)
    for group, roles in [("B", ["b_gain"]), ("C", ["c_main", "c_b_overlap"])]:
        rows, phi, p, y, delta = load_group(root, group)
        expected = {r["sample_id"]: r for r in read_csv(split) if r["role"] in roles}
        require(set(expected) == {r["sample_id"] for r in rows}, "coverage")
        for row in rows:
            key = row["sample_id"]
            require(
                row["seed"] == "42"
                and labels[key] == float(row["y"])
                and all(
                    row[k] == v for k, v in expected[key].items() if k != "clip_id"
                ),
                key,
            )
        report[group] = dict(
            shape=list(phi.shape),
            roles=Counter(r["role"] for r in rows),
            videos=len({r["video_id"] for r in rows}),
            constant_dims=int((np.ptp(phi, 0) == 0).sum()),
        )
        if group == "B":
            b = rows
            report["B"]["mean_delta"] = delta.mean(0).tolist()
        else:
            old = [ref[r["sample_id"]] for r in rows]
            np.testing.assert_array_equal(
                matrix(rows, ["p_T", "p_A", "p_V", "p_concat"]),
                matrix(
                    old,
                    ["pred_Fixed-T", "pred_Fixed-A", "pred_Fixed-V", "pred_Concat-TAV"],
                ),
            )
            videos = {r["video_id"] for r in b}
            require(
                all(
                    (r["video_id"] in videos) == (r["role"] == "c_b_overlap")
                    for r in rows
                ),
                "video overlap",
            )
    report["fold_sizes"] = np.bincount(freeze(root, b))[1:].tolist()
    report["fold_sha256"] = sha256(root / "folds.csv")
    write_json(root / "audit.json", report)
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("archive", "split", "meta", "s1"):
        parser.add_argument(name, type=Path)
    audit(**vars(parser.parse_args()))
