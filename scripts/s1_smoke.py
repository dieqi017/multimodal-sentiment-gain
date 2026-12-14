"""用冻结清单中的四条 A 组片段检查 S1 模型。"""
import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from s0.data import SAMPLE_RATE, _audio, _frames, metadata
from s0.io import read_csv, sha256, write_json
from s0.training import load, load_weights, make_optimizer, save, seed_all, trainable_weights, use_bf16
from s1.model import S1Regressor, regression_loss


def samples_for_check(root, manifest, config):
    if sha256(manifest) != config["dataset"]["manifest_sha256"]:
        raise ValueError("split hash mismatch")
    roles = {row["sample_id"]: row["role"] for row in read_csv(manifest)}
    rows, errors = metadata(root / "meta.csv")
    if errors:
        raise ValueError(errors[0])
    groups = {"a_fit": [], "a_early_stop": []}
    selected = ("aqgy3_0001/00000", "aqgy4_0018/00008", "aqgy3_0005/00000", "aqgy5_0006/00026")
    for row in rows:
        key = row["sample_id"]
        if key not in selected:
            continue
        media = root / row["media_path"]
        frames, valid = _frames(media)
        groups[roles[key]].append(dict(sample_id=key, label=row["label"], text=row["text"],
                                       frames=frames[valid], audio=_audio(media)))
    limit = config["inputs"]["audio"]["max_window_seconds"] * SAMPLE_RATE
    for group in groups.values():
        if len(group) != 2 or sum(len(x["audio"]) > limit for x in group) != 1:
            raise ValueError("expected one short and one multi-window clip per group")
    return groups["a_fit"], groups["a_early_stop"]


def check(kind, config, train, valid, checkpoint):
    seed_all(config["seed"])
    torch.cuda.reset_peak_memory_stats()
    model = S1Regressor(kind, config).cuda()
    optimizer = make_optimizer(model, config["training"])
    heads = [path.head for path in model.paths] if kind == "paths" else [model.head]
    before = [head[-1].weight.detach().clone() for head in heads]
    for sample in train:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model([sample])
        loss = regression_loss(prediction, torch.tensor([sample["label"]], device="cuda"))
        (loss.sum() / len(train)).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["training"]["max_grad_norm"],
                                          error_if_nonfinite=True)
    for name, param in model.named_parameters():
        if param.requires_grad != (param.grad is not None):
            raise ValueError(f"unexpected gradient state: {name}")
    optimizer.step()
    if any(torch.equal(start, head[-1].weight) for start, head in zip(before, heads)):
        raise ValueError("head did not update")
    del optimizer, heads, prediction, loss
    model.eval()
    with torch.inference_mode():
        expected = model(valid)
        single = torch.cat([model([sample]) for sample in valid])
        torch.testing.assert_close(expected, single, atol=1e-4, rtol=1e-4)
    save(checkpoint, dict(format=1, config=config, kind=kind, weights=trainable_weights(model)))
    del model
    gc.collect()
    state = load(checkpoint)
    restored = S1Regressor(state["kind"], state["config"]).cuda().eval()
    load_weights(restored, state["weights"])
    with torch.inference_mode():
        actual = restored(valid)
        torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-6)
    return dict(grad_norm=float(norm), output_shape=list(actual.shape),
                batch_max_diff=float((expected - single).abs().max()),
                reload_max_diff=float((expected - actual).abs().max()),
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(Path("configs/s1.json").read_text(encoding="utf-8"))
    if not use_bf16(torch.device("cuda")):
        raise RuntimeError("native CUDA BF16 required for this check")
    train, valid = samples_for_check(args.data_root, args.manifest, config)
    report = dict(config=config, gpu=torch.cuda.get_device_name(),
                  train=[s["sample_id"] for s in train], valid=[s["sample_id"] for s in valid])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        for kind in ("paths", "concat"):
            report[kind] = check(kind, config, train, valid, Path(temp) / "model.pt")
            print(kind, report[kind], flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
