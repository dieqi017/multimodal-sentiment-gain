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
from .training import evaluate, fit, check_paths


def datasets(args, config):
    ds = config["dataset"]
    if sha256(args.split) != ds["manifest_sha256"]:
        raise ValueError("frozen split SHA-256 mismatch")
    splits = ("train",) if args.paths_only else ("train", "valid")
    original, errors = metadata(args.meta, splits=splits)
    if errors:
        raise ValueError(errors[0])
    source = {row["sample_id"]: row for row in original}
    cache = {row["sample_id"]: row for row in manifest_rows(args.cache_manifest, "hpc", splits=splits)}
    expected = dict(a_fit=8, a_early_stop=4) if args.profile == "pilot" else dict(a_fit=1802, a_early_stop=405)
    if not args.paths_only:
        expected.update(dict(c_main=4, c_b_overlap=2) if args.profile == "pilot" else
                        dict(c_main=509, c_b_overlap=138))
    groups = {role: [] for role in expected}
    if (ds["train_role"], ds["early_stop_role"], ds["primary_dev_role"], ds["full_dev_roles"]) != (
            "a_fit", "a_early_stop", "c_main", ["c_main", "c_b_overlap"]):
        raise ValueError("incorrect S1 role assignment")
    for row in read_csv(args.split):
        key, role = row["sample_id"], row["role"]
        if role == "b_gain":
            continue
        if args.paths_only and role in ("c_main", "c_b_overlap"):
            continue
        if args.profile == "pilot" and len(groups[role]) >= expected[role]:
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
    if {role: len(group) for role, group in groups.items()} != expected:
        raise ValueError("S1 coverage mismatch")
    root = args.cache_manifest.parent
    return (Clips(groups["a_fit"], root, "train", True),
            Clips(groups["a_early_stop"], root, "train", True),
            None if args.paths_only else Clips(groups["c_main"] + groups["c_b_overlap"], root, "valid", True))


def execute(args):
    config = json.loads(args.config.read_text(encoding="utf-8"))
    cfg = config["training"]
    if (cfg["precision"], cfg["optimizer"], cfg["loss"]) != ("bf16", "adamw", "mse"):
        raise ValueError("expected BF16, AdamW and MSE")
    if args.profile == "pilot":
        cfg.update(epochs=2, effective_batch=4)
    if args.micro_batch is not None:
        cfg["micro_batch"] = args.micro_batch
    if config["model"].get("path_variant", "v1") != "v1":
        raise ValueError("use the V1 base configuration and select V2-C with --v2c")
    if args.v2c:
        if args.profile == "full":
            if not args.v1_inputs or sha256(args.v1_inputs) != (
                    "09fdd6d04fd83a8b88c5b570fd90ea3e5fa6131cdf000beef6b1149b1a437421"):
                raise ValueError("expected original 3339855 inputs.json")
            reference = json.loads(args.v1_inputs.read_text(encoding="utf-8"))
            if (config != reference["config"] or sha256(args.cache_manifest) != reference["cache_sha256"]
                    or sha256(args.meta) != reference["meta_sha256"]):
                raise ValueError("V2-C requires the 3339855 inputs and budget, including --micro-batch 2")
        config["model"]["path_variant"] = "v2c"
    if min(cfg[k] for k in ("epochs", "patience", "micro_batch", "effective_batch")) < 1 or (
            cfg["effective_batch"] % cfg["micro_batch"]):
        raise ValueError("invalid training budget")
    if not torch.cuda.is_available() or not use_bf16(torch.device("cuda")):
        raise RuntimeError("native CUDA BF16 required")
    train, early, dev = datasets(args, config)
    inputs = dict(config=config, profile=args.profile, cache_sha256=sha256(args.cache_manifest),
                  meta_sha256=sha256(args.meta), gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__))
    if args.paths_only:
        inputs["scope"] = "paths_only"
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
    if args.paths_only:
        selection = fit("paths", run / "paths", inputs, train, early)
        check_paths(run, inputs, early, selection)
        print(f"S1_PATHS_{args.profile.upper()}_OK", run, os.environ.get("SLURM_JOB_ID", "local"))
        return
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
    parser.add_argument("--paths-only", action="store_true")
    parser.add_argument("--v2c", action="store_true", help="train the frozen V2-C paths")
    parser.add_argument("--v1-inputs", type=Path, help="original 3339855 inputs.json for V2-C full")
    args = parser.parse_args()
    args.paths_only |= args.v2c
    args.run_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.run_dir) + ".lock", timeout=0):
        execute(args)


if __name__ == "__main__":
    main()
