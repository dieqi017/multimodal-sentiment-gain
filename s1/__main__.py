"""S1 成对训练、重载最佳权重和开发集诊断。"""
import argparse
import gc
import json
import os
from pathlib import Path

import torch
from filelock import FileLock

from s0.data import Clips, manifest_rows, metadata
from s0.io import read_csv, sha256, write_json
from s0.training import use_bf16
from .diagnostics import diagnose
from .training import evaluate, fit


def datasets(args, config):
    ds = config["dataset"]
    if sha256(args.split) != ds["manifest_sha256"]:
        raise ValueError("frozen split SHA-256 mismatch")
    original, errors = metadata(args.meta)
    if errors:
        raise ValueError(errors[0])
    source = {row["sample_id"]: row for row in original}
    cache = {row["sample_id"]: row for row in manifest_rows(args.cache_manifest, "hpc")}
    groups = {name: [] for name in ("a_fit", "a_early_stop", "c_main", "c_b_overlap")}
    limits = {"a_fit": 8, "a_early_stop": 4, "c_main": 4, "c_b_overlap": 2}
    if (ds["train_role"], ds["early_stop_role"], ds["primary_dev_role"], ds["full_dev_roles"]) != (
            "a_fit", "a_early_stop", "c_main", ["c_main", "c_b_overlap"]):
        raise ValueError("incorrect S1 role assignment")
    for row in read_csv(args.split):
        key, role = row["sample_id"], row["role"]
        if role == "b_gain":
            continue
        if args.profile == "pilot" and len(groups[role]) >= limits[role]:
            continue
        item = cache[key]
        if any(row[field] != item[field] for field in ("video_id", "clip_id", "split")):
            raise ValueError(f"cache ID mismatch: {key}")
        if (source[key]["split"] != item["split"] or source[key]["text"] != item["text"]
                or source[key]["label"] != float(item["label"])
                or item["cache_path"] != f"cache/{item['media_sha256']}.npz"):
            raise ValueError(f"cache metadata mismatch: {key}")
        if not (args.cache_manifest.parent / item["cache_path"]).is_file():
            raise FileNotFoundError(item["cache_path"])
        groups[role].append(dict(item, **row))
    expected = limits if args.profile == "pilot" else dict(a_fit=1802, a_early_stop=405, c_main=509, c_b_overlap=138)
    if {role: len(group) for role, group in groups.items()} != expected:
        raise ValueError("S1 coverage mismatch")
    root = args.cache_manifest.parent
    return (Clips(groups["a_fit"], root, "train", True),
            Clips(groups["a_early_stop"], root, "train", True),
            Clips(groups["c_main"] + groups["c_b_overlap"], root, "valid", True))


def execute(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = config["training"]
    if (cfg["precision"], cfg["optimizer"], cfg["loss"]) != ("bf16", "adamw", "mse"):
        raise ValueError("expected BF16, AdamW and MSE")
    if args.profile == "pilot":
        cfg.update(epochs=2, effective_batch=4)
    if args.micro_batch is not None:
        cfg["micro_batch"] = args.micro_batch
    if min(cfg[k] for k in ("epochs", "patience", "micro_batch", "effective_batch")) < 1 or (
            cfg["effective_batch"] % cfg["micro_batch"]):
        raise ValueError("invalid training budget")
    if not torch.cuda.is_available() or not use_bf16(torch.device("cuda")):
        raise RuntimeError("native CUDA BF16 required")
    train, early, dev = datasets(args, config)
    inputs = dict(config=config, profile=args.profile, cache_sha256=sha256(args.cache_manifest),
                  meta_sha256=sha256(args.meta), gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__))
    root = Path(__file__).resolve().parents[1]
    inputs["source_sha256"] = {
        path.relative_to(root).as_posix(): sha256(path)
        for package in ("s0", "s1") for path in sorted((root / package).glob("*.py"))
    }
    run = args.run_dir
    snapshot = run / "inputs.json"
    if args.resume:
        if json.loads(snapshot.read_text(encoding="utf-8")) != inputs:
            raise ValueError("resume inputs changed")
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(snapshot, inputs)
    print(args.profile, inputs, len(train), len(early), len(dev), flush=True)
    selection = {}
    for kind in ("paths", "concat"):
        selection[kind] = fit(kind, run / kind, inputs, train, early)
        gc.collect()
    predictions, timing = {}, {}
    for kind in ("paths", "concat"):
        predictions[kind], timing[kind] = evaluate(kind, run / kind, inputs, dev)
        gc.collect()
    diagnose(run, dev.rows, predictions["paths"], predictions["concat"], inputs, selection, timing)
    print(f"S1_{args.profile.upper()}_OK", run, os.environ.get("SLURM_JOB_ID", "local"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/s1.json"))
    parser.add_argument("--profile", choices=("pilot", "full"), required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--micro-batch", type=int)
    args = parser.parse_args()
    args.run_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.run_dir) + ".lock", timeout=0):
        execute(args)


if __name__ == "__main__":
    main()
