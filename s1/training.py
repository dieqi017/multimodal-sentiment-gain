"""训练及选模仅使用 A 的拟合组和早停组。"""
import math
import time

import numpy as np
import torch

from s0.io import read_csv, sha256, write_csv, write_json
from s0.training import (load, load_weights, lr_schedule, make_loader, make_optimizer,
                         restore_rng, rng_state, save, seed_all, train_epoch, trainable_weights)
from .model import S1Regressor, regression_loss
from .interventions import measure, summarize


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


def publish_best(run, kind, inputs, best, weights):
    save(run / "best.pt", dict(format=1, kind=kind, inputs=inputs, **best, weights=weights))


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
    curve = run / "curve.csv"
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
        # last.pt 先提交。若写最优权重前被中断，最新轮本身就能重建 best.pt。
        if best["epoch"] == len(history):
            publish_best(run, kind, inputs, best, state["weights"])
        if curve.exists():
            recorded = read_csv(curve)
            if len(recorded) == len(history):
                for field in ("checkpoint_seconds", "epoch_seconds"):
                    value = recorded[-1][field]
                    history[-1][field] = float(value) if value else None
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
                            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                            checkpoint_seconds=None, epoch_seconds=None))
        save_start = time.perf_counter()
        weights = trainable_weights(model)
        if best is None or score < best["score"]:
            best = dict(epoch=epoch, score=score, mae=scores)
        save(last, dict(format=1, kind=kind, inputs=inputs, history=history, best=best,
                        weights=weights, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), rng=rng_state(torch.device("cuda"))))
        if best["epoch"] == epoch:
            publish_best(run, kind, inputs, best, weights)
        history[-1]["checkpoint_seconds"] = time.perf_counter() - save_start
        history[-1]["epoch_seconds"] = time.perf_counter() - start
        write_csv(curve, list(history[0]), history)
        print(kind, history[-1], flush=True)

    if not curve.exists() or len(read_csv(curve)) != len(history):
        write_csv(curve, list(history[0]), history)
    summary = dict(kind=kind, best_epoch=best["epoch"], early_mae=best["mae"],
                   selection_mae=best["score"], epochs=len(history),
                   trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   total_parameters=sum(p.numel() for p in model.parameters()))
    if kind == "paths":
        summary["best_fixed"] = min(columns, key=best["mae"].get)
    write_json(run / "selection.json", summary)
    return summary


def restore_best(kind, run, inputs):
    state = load(run / "best.pt")
    if state["inputs"] != inputs or state["kind"] != kind:
        raise ValueError("wrong best checkpoint")
    config = inputs["config"]
    model = S1Regressor(kind, config).cuda()
    load_weights(model, state["weights"])
    return model.eval(), state["epoch"]


@torch.inference_mode()
def check_paths(run, inputs, early, selection):
    model, epoch = restore_best("paths", run / "paths", inputs)
    if epoch != selection["best_epoch"]:
        raise ValueError("selected epoch mismatch")
    micro = inputs["config"]["training"]["micro_batch"]
    predictions, effects, norms, ids = [], [], [], []
    for batch in make_loader(early, micro, 0, False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            baseline, changes, rms = measure(model, batch)
        ids.extend(sample["sample_id"] for sample in batch)
        predictions.append(baseline.cpu())
        effects.append(changes.cpu())
        if rms is not None:
            norms.append(rms.cpu())
    if ids != [row["sample_id"] for row in early.rows] or len(set(ids)) != len(early):
        raise ValueError("early reload ID mismatch")
    p = torch.cat(predictions).numpy().astype(float)
    y = np.array([float(row["label"]) for row in early.rows])
    mae = np.abs(p - y[:, None]).mean(0)
    np.testing.assert_allclose(mae, [selection["early_mae"][k] for k in "TAV"], rtol=0, atol=1e-10)
    report = summarize(torch.cat(effects), torch.cat(norms) if norms else None)
    rows = [dict(sample_id=key, **dict(zip("TAV", pred, strict=True)))
            for key, pred in zip(ids, p, strict=True)]
    write_csv(run / "early_predictions.csv", list(rows[0]), rows)
    write_json(run / "paths_reload.json", dict(
        selection=selection, reload_mae=mae.tolist(), role="a_early_stop", count=len(ids),
        checkpoint_sha256=sha256(run / "paths" / "best.pt"), interventions=report))


def evaluate(kind, run, inputs, dev):
    model, _ = restore_best(kind, run, inputs)
    config = inputs["config"]
    torch.cuda.synchronize()
    start = time.perf_counter()
    outputs = predict(model, dev, config["training"]["micro_batch"])
    elapsed = time.perf_counter() - start
    return outputs, dict(seconds=elapsed, clips_per_second=len(dev) / elapsed,
                         ms_per_clip=elapsed * 1000 / len(dev))
