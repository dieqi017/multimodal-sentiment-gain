"""训练及选模仅使用 A 的拟合组和早停组。"""
import math
import time

import numpy as np
import torch

from s0.io import write_csv, write_json
from s0.training import (load, load_weights, lr_schedule, make_loader, make_optimizer,
                         restore_rng, rng_state, save, seed_all, train_epoch, trainable_weights)
from .model import S1Regressor, regression_loss


@torch.inference_mode()
def predict(model, dataset, batch_size):
    model.eval()
    outputs = {}
    for batch in make_loader(dataset, batch_size, 0, False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values = model(batch).float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("non-finite predictions")
        for sample, prediction in zip(batch, values, strict=True):
            outputs[sample["sample_id"]] = prediction.astype(float)
    if len(outputs) != len(dataset):
        raise ValueError("incomplete or duplicate predictions")
    return outputs


def fit(kind, run, inputs, train, early):
    config = inputs["config"]
    seed = config["seed"]
    cfg = config["training"]
    micro, effective = cfg["micro_batch"], cfg["effective_batch"]
    columns = ("T", "A", "V") if kind == "paths" else ("concat",)
    seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    model = S1Regressor(kind, config).cuda()
    optimizer = make_optimizer(model, cfg)
    steps = math.ceil(len(train) / effective) * cfg["epochs"]
    scheduler = lr_schedule(optimizer, steps, False, cfg["warmup_fraction"])
    last = run / "last.pt"
    history = []
    best = None
    if last.exists():
        state = load(last)
        if state["inputs"] != inputs or state["kind"] != kind:
            raise ValueError("incompatible checkpoint")
        load_weights(model, state["weights"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"])
        history, best = state["history"], state["best"]
        del state

    for epoch in range(len(history) + 1, cfg["epochs"] + 1):
        if best and len(history) - best["epoch"] >= cfg["patience"]:
            break
        torch.cuda.synchronize()
        start = time.perf_counter()
        loader = make_loader(train, micro, seed + epoch, True)
        mse, updates = train_epoch(model, loader, optimizer, scheduler, effective,
                                   torch.device("cuda"), True, per_clip_loss=regression_loss,
                                   max_grad_norm=cfg["max_grad_norm"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        estimates = predict(model, early, micro)
        errors = [np.abs(estimates[row["sample_id"]] - float(row["label"])) for row in early.rows]
        scores = dict(zip(columns, np.mean(errors, axis=0).tolist(), strict=True))
        score = sum(scores.values()) / len(columns)
        history.append(dict(epoch=epoch, train_mse=mse, selection_mae=score,
                            **{f"mae_{name}": value for name, value in scores.items()},
                            optimizer_steps=updates, train_seconds=elapsed,
                            train_clips_per_second=len(train) / elapsed,
                            early_seconds=time.perf_counter() - start - elapsed,
                            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20))
        weights = trainable_weights(model)
        if best is None or score < best["score"]:
            best = dict(epoch=epoch, score=score, mae=scores, weights=weights)
        # 最优权重与最新训练状态一起原子保存，避免中断后跨轮次错配。
        save(last, dict(format=1, kind=kind, inputs=inputs, history=history, best=best,
                        weights=weights, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state(torch.device("cuda"))))
        print(kind, history[-1], flush=True)

    save(run / "best.pt", dict(format=1, kind=kind, inputs=inputs, **best))
    write_csv(run / "curve.csv", list(history[0]), history)
    summary = dict(kind=kind, best_epoch=best["epoch"], early_mae=best["mae"],
                   selection_mae=best["score"], epochs=len(history),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   total_parameters=sum(p.numel() for p in model.parameters()))
    if kind == "paths":
        summary["best_fixed"] = min(columns, key=best["mae"].get)
    write_json(run / "selection.json", summary)
    return summary


def evaluate(kind, run, inputs, dev):
    state = load(run / "best.pt")
    if state["inputs"] != inputs or state["kind"] != kind:
        raise ValueError("wrong best checkpoint")
    config = inputs["config"]
    model = S1Regressor(kind, config).cuda()
    load_weights(model, state["weights"])
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = predict(model, dev, config["training"]["micro_batch"])
    elapsed = time.perf_counter() - start
    return outputs, dict(seconds=elapsed, clips_per_second=len(dev) / elapsed,
                         ms_per_clip=elapsed * 1000 / len(dev))
