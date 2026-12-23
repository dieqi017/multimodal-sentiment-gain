"""冻结 3349154 的三路，复用 3339855 的同条件 Concat 输出。"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from s0.data import Clips
from s0.io import read_csv, sha256, write_json
from s0.training import load, load_weights, seed_all, use_bf16
from s1.training import predict
from scripts.s2_export import (FIELDS, INPUTS, PAIRED, ExportPaths, check_hash,
                               datasets, export)

CHECKPOINT = "d3b6a97f9825e39a756a90b541d30abbc4c573965ca3f79acf586827a85dadc1"
FILES = {
    "inputs.json": "6e17270bf23e8eb96b93cdba84fee1d5b6ba0d2e4d0f4739db84fb93a7a1c5c4",
    "paths/selection.json": "53ec2440d2792175a3e12c2e3e6891e5fbe1461763a4c55615ff5323d3a2a671",
    "paths_reload.json": "740a38e1699d29bec9b20c12d39bed2dc84215723332beedf8824d1300733f26",
    "early_predictions.csv": "e944cfd01edf1266f59a53510043ea47a6ada3ddbe5e9af977d87f737178d684",
}


def verify_inputs(run, original, split):
    for name, digest in FILES.items():
        check_hash(run / name, digest)
    check_hash(original / "inputs.json", INPUTS)
    check_hash(original / "paired.csv", PAIRED)
    inputs = json.loads((run / "inputs.json").read_text(encoding="utf-8"))
    old = json.loads((original / "inputs.json").read_text(encoding="utf-8"))
    old["config"]["model"]["path_variant"] = "v2c"
    if any(inputs[key] != old[key] for key in ("config", "cache_sha256", "meta_sha256", "profile")):
        raise ValueError("incompatible Concat inputs")
    check_hash(split, inputs["config"]["dataset"]["manifest_sha256"])
    code = Path(__file__).resolve().parents[1]
    for name, digest in inputs["source_sha256"].items():
        check_hash(code / name, digest)
    return inputs


def check_reload(model, run, split, cache):
    expected = read_csv(run / "early_predictions.csv")
    ids = [r["sample_id"] for r in read_csv(split) if r["role"] == "a_early_stop"]
    if len(ids) != 405 or ids != [r["sample_id"] for r in expected]:
        raise ValueError("early IDs mismatch")
    items = {r["sample_id"]: r for r in read_csv(cache) if r["split"] == "train"}
    early = Clips([items[key] for key in ids], cache.parent, "train", True)
    model.features = {}
    actual = predict(model, early, 2)
    np.testing.assert_array_equal(
        [actual[key] for key in ids], [[float(row[k]) for k in "TAV"] for row in expected])


def paired_concat(rows, reference):
    old = {r["sample_id"]: r for r in reference}
    ids = {r["sample_id"] for r in rows}
    if len(ids) != len(rows) or len(old) != len(reference) or ids != old.keys():
        raise ValueError("Concat ID mismatch")
    result = {}
    for row in rows:
        key = row["sample_id"]
        ref = old[key]
        value = float(ref["pred_Concat-TAV"])
        if (any(row[k] != ref[k] for k in FIELDS) or ref["seed"] != "42"
                or float(row["label"]) != float(ref["label"]) or not np.isfinite(value)):
            raise ValueError(f"Concat metadata mismatch: {key}")
        result[key] = np.array([value])
    return result


def execute(repo, out, commit):
    start = time.perf_counter()
    root = repo / "runs/s1-v2c-full-3349154"
    run = root / "run"
    original = repo / "runs/s1-full-3339855/run"
    split = root / "split/split_manifest.csv"
    cache = repo / "runs/s0-hpc-audit-3187226/manifest.csv"
    inputs = verify_inputs(run, original, split)
    check_hash(cache, inputs["cache_sha256"])
    checkpoint = run / "paths/best.pt"
    check_hash(checkpoint, CHECKPOINT)
    if not torch.cuda.is_available() or not use_bf16(torch.device("cuda")):
        raise RuntimeError("native CUDA BF16 required")
    seed_all(42)
    state = load(checkpoint)
    if state["kind"] != "paths" or state["inputs"] != inputs or state["epoch"] != 7:
        raise ValueError("wrong 3349154 checkpoint")
    model = ExportPaths("paths", inputs["config"]).cuda()
    load_weights(model, state["weights"])
    del state
    model.eval()
    check_reload(model, run, split, cache)
    b, c = datasets(split, cache)
    concat = paired_concat(c.rows, read_csv(original / "paired.csv"))
    out.mkdir(parents=True, exist_ok=False)
    for name, dataset in (("B", b), ("C", c)):
        model.features = {}
        pred = predict(model, dataset, 2)
        export(out, name, dataset.rows, pred, model.features, concat if name == "C" else None)
    write_json(out / "summary.json", dict(
        job=os.environ["SLURM_JOB_ID"], commit=commit, s1_job=3349154, inputs=inputs,
        files=FILES, paths_sha256=CHECKPOINT, epoch=7, early_exact_count=405,
        concat_job=3339855, paired_sha256=PAIRED, exporter_sha256=sha256(__file__),
        seconds=time.perf_counter()-start, gpu=torch.cuda.get_device_name()))
    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_bytes(sums.encode())
    print("V2C_EXPORT_OK", out, len(b), len(c), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("commit")
    execute(**vars(parser.parse_args()))
