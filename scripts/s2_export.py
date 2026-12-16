"""CH-SIMS v2(s) 3339855 冻结导出。只对 B 和 C 的缓存做推理。"""
import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from s0.data import Clips
from s0.io import atomic_target, read_csv, sha256, write_csv, write_json
from s0.model import _masked_mean
from s0.training import load, load_weights, seed_all, use_bf16
from s1.model import S1Regressor
from s1.training import predict

# 本轮 S1 回传原件，包含配置、骨干版本、清单与源文件哈希。
INPUTS = "09fdd6d04fd83a8b88c5b570fd90ea3e5fa6131cdf000beef6b1149b1a437421"
PAIRED = "037b97ff08c8de35c8c3a6f3fc4996cf041bc0ac576bd4ad3593f87f28c7813a"
ROLES = {"b_gain": (515, 32), "c_main": (509, 89), "c_b_overlap": (138, 31)}
FIELDS = ("sample_id", "video_id", "split", "role", "shares_a_fit_video",
          "shares_a_early_stop_video", "shares_b_gain_video")


def check_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}, got {actual}")


def partition(rows):
    groups = {role: [] for role in ROLES}
    seen = set()
    for row in rows:
        role, key = row["role"], row["sample_id"]
        if key in seen:
            raise ValueError(f"duplicate sample: {key}")
        seen.add(key)
        if role in ("a_fit", "a_early_stop"):
            continue
        if role not in groups or row["split"] != ("train" if role == "b_gain" else "valid"):
            raise ValueError(f"invalid role/split: {key}")
        groups[role].append(row)
    videos = {k: {r["video_id"] for r in v} for k, v in groups.items()}
    b = videos["b_gain"]
    for role, group in groups.items():
        if (len(group), len(videos[role])) != ROLES[role]:
            raise ValueError(f"coverage mismatch: {role}")
        for r in group:
            shared = r["video_id"] in b
            if shared != (role != "c_main") or r["shares_b_gain_video"] != str(int(shared)):
                raise ValueError(f"B overlap mismatch: {r['sample_id']}")
    return groups["b_gain"], groups["c_main"] + groups["c_b_overlap"]


def datasets(split, cache):
    b, c = partition(read_csv(split))
    wanted = {r["sample_id"]: r for r in b + c}
    # 缓存清单已锁定哈希。只提取目标 ID 的缓存路径、文本和标签。
    for item in read_csv(cache):
        row = wanted.get(item["sample_id"])
        if row is None:
            continue
        if ("cache_path" in row or item["profile"] != "hpc"
                or any(row[k] != item[k] for k in ("video_id", "clip_id", "split"))
                or item["cache_path"] != f"cache/{item['media_sha256']}.npz"):
            raise ValueError(f"invalid cache entry: {item['sample_id']}")
        row.update(item)
    for row in wanted.values():
        if "cache_path" not in row or not (cache.parent / row["cache_path"]).is_file():
            raise FileNotFoundError(row["sample_id"])
    return Clips(b, cache.parent, "train", True), Clips(c, cache.parent, "valid", True)


def pool(sequences):
    phi = torch.cat([_masked_mean(x, mask) for x, mask in sequences], dim=1)
    if phi.shape[1] != 384 or not torch.isfinite(phi).all():
        raise ValueError("invalid pre-interaction representation")
    return phi


class ExportPaths(S1Regressor):
    def encode(self, samples):
        sequences = super().encode(samples)
        for sample, vector in zip(samples, pool(sequences).cpu().numpy(), strict=True):
            self.features[sample["sample_id"]] = vector
        return sequences


def restore(run, kind, inputs, digest):
    folder = run / kind
    path = folder / "best.pt"
    check_hash(path, digest)
    selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    state = load(path)
    epoch = {"paths": 20, "concat": 10}[kind]
    if (state["inputs"] != inputs or state["kind"] != kind or state["epoch"] != epoch
            or selection["kind"] != kind or selection["best_epoch"] != epoch
            or selection["early_mae"] != state["mae"] or selection["selection_mae"] != state["score"]
            or (kind == "paths" and selection["best_fixed"] != "T")):
        raise ValueError(f"wrong S1 checkpoint or selection: {kind}")
    cls = ExportPaths if kind == "paths" else S1Regressor
    model = cls(kind, inputs["config"]).cuda()
    load_weights(model, state["weights"])
    return model.requires_grad_(False).eval()


def compare(rows, reference, predictions, columns):
    ids = {r["sample_id"] for r in rows}
    ref = {r["sample_id"]: r for r in reference}
    if len(ids) != len(rows) or len(ref) != len(reference) or ids != ref.keys() or ids != predictions.keys():
        raise ValueError("C sample ID mismatch")
    errors = []
    for row in rows:
        key = row["sample_id"]
        old = ref[key]
        if (any(row[f] != old[f] for f in FIELDS) or old["seed"] != "42"
                or float(row["label"]) != float(old["label"])):
            raise ValueError(f"C metadata mismatch: {key}")
        errors.append(np.abs(predictions[key] - [float(old["pred_" + k]) for k in columns]))
    maximum = np.max(errors, axis=0)
    print("C reload max_abs_diff", dict(zip(columns, maximum.tolist())), flush=True)
    if not np.all(maximum == 0):
        raise ValueError(f"C prediction mismatch: {rows[np.argmax(np.max(errors, axis=1))]['sample_id']}")
    return dict(zip(columns, maximum.tolist(), strict=True))


def targets(y, p):
    if np.shape(p) != (3,) or not np.isfinite([y, *p]).all() or abs(y) > 1:
        raise ValueError("invalid label or predictions")
    t, a, v = map(float, p)
    et, ea, ev = (abs(y - x) for x in (t, a, v))
    m = (t + a + v) / 3
    return dict(y=y, p_T=t, p_A=a, p_V=v, e_T=et, e_A=ea, e_V=ev,
                delta_A=et-ea, delta_V=et-ev, m=m, r=y-m)


def export(out, name, rows, preds, features, concat=None):
    keys = [r["sample_id"] for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != preds.keys() or set(keys) != features.keys():
        raise ValueError("incomplete or duplicate output")
    phi = np.stack([features[k] for k in keys]).astype(np.float32)
    if phi.shape != (len(keys), 384) or not np.isfinite(phi).all():
        raise ValueError("invalid phi")
    records = []
    for row, key in zip(rows, keys, strict=True):
        record = {f: row[f] for f in FIELDS}
        record.update(seed=42, **targets(float(row["label"]), preds[key]))
        if concat is not None:
            record["p_concat"] = float(concat[key][0])
        records.append(record)
    write_csv(out / f"{name}.csv", list(records[0]), records)
    with atomic_target(out / f"{name}.npz") as temp:
        np.savez_compressed(temp, sample_id=np.asarray(keys), phi=phi)


def execute(args):
    root = args.s1_dir
    run = root / "run"
    split = root / "split/split_manifest.csv"
    check_hash(run / "inputs.json", INPUTS)
    check_hash(run / "paired.csv", PAIRED)
    inputs = json.loads((run / "inputs.json").read_text(encoding="utf-8"))
    cfg = inputs["config"]
    check_hash(split, cfg["dataset"]["manifest_sha256"])
    check_hash(args.cache_manifest, inputs["cache_sha256"])
    code = Path(__file__).resolve().parents[1]
    for filename, digest in inputs["source_sha256"].items():
        check_hash(code / filename, digest)
    if not torch.cuda.is_available() or not use_bf16(torch.device("cuda")):
        raise RuntimeError("native CUDA BF16 required")
    seed_all(cfg["seed"])
    b, c = datasets(split, args.cache_manifest)
    ref = read_csv(run / "paired.csv")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    batch = cfg["training"]["micro_batch"]
    start = time.perf_counter()
    baseline = restore(run, "concat", inputs, args.concat_sha256)
    concat = predict(baseline, c, batch)
    diff = compare(c.rows, ref, concat, ["Concat-TAV"])
    del baseline
    paths = restore(run, "paths", inputs, args.paths_sha256)
    paths.features = {}
    cp = predict(paths, c, batch)
    diff.update(compare(c.rows, ref, cp, ["Fixed-T", "Fixed-A", "Fixed-V"]))
    export(out, "C", c.rows, cp, paths.features, concat)
    paths.features = {}
    bp = predict(paths, b, batch)
    export(out, "B", b.rows, bp, paths.features)
    write_json(out / "summary.json", dict(
        s1_job=3339855, job=os.getenv("SLURM_JOB_ID"), inputs=inputs, inputs_sha256=INPUTS,
        paired_sha256=PAIRED, exporter_sha256=sha256(__file__), paths_sha256=args.paths_sha256,
        concat_sha256=args.concat_sha256, epochs=dict(paths=20, concat=10),
        roles=Counter(r["role"] for r in b.rows + c.rows), max_abs_diff=diff,
        seconds=time.perf_counter()-start, gpu=torch.cuda.get_device_name(),
        torch_version=str(torch.__version__), peak_bytes=torch.cuda.max_memory_allocated()))
    files = ["B.csv", "B.npz", "C.csv", "C.npz", "summary.json"]
    with atomic_target(out / "SHA256SUMS") as tmp:
        tmp.write_bytes("".join(f"{sha256(out / f)}  {f}\n" for f in files).encode())
    print("S2_EXPORT_OK", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("s1-dir", "cache-manifest", "output-dir"):
        parser.add_argument("--" + flag, type=Path, required=True)
    for kind in ("paths", "concat"):
        parser.add_argument(f"--{kind}-sha256", required=True)
    execute(parser.parse_args())
