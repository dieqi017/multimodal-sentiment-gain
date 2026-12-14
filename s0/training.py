import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import Clips, manifest_rows
from .io import atomic_target, sha256, write_csv, write_json
from .model import Regressor


PREDICTION_FIELDS = ("split", "seed", "sample_id", "label", "prediction")


def choose_device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"unavailable device: {value}")
    return device


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state(device):
    name, values, position, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, values.tolist(), position, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])


def restore_rng(state):
    random.setstate(state["python"])
    name, values, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def make_loader(dataset, batch_size, seed, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed), collate_fn=list)


def make_optimizer(model, config):
    norm_names = {f"{name}.{parameter}" for name, module in model.named_modules()
                  if isinstance(module, nn.LayerNorm) for parameter, _ in module.named_parameters(recurse=False)}
    groups = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            encoder = name.split(".", 1)[0] in {"text", "audio", "vision"}
            lr = config["encoder_lr" if encoder else "head_lr"]
            no_decay = name.endswith((".bias", ".in_proj_bias")) or name in norm_names
            decay = 0.0 if no_decay else config.get("weight_decay", 0.01)
            groups.setdefault((lr, decay), []).append(parameter)
    return torch.optim.AdamW([dict(params=params, lr=lr, weight_decay=decay)
                              for (lr, decay), params in groups.items()])


def lr_schedule(optimizer, updates, smoke, warmup_fraction=0.1):
    warmup = max(1, math.ceil(updates * warmup_fraction))

    def factor(step):
        if smoke:
            return 1.0
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, (updates - step) / max(1, updates - warmup))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def use_bf16(device):
    return device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)


def train_epoch(model, loader, optimizer, scheduler, effective_batch, device, bf16,
                *, per_clip_loss=None, max_grad_norm=1.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    pending = updates = count = 0
    loss_total = 0.0
    for index, batch in enumerate(loader, 1):
        labels = torch.tensor([sample["label"] for sample in batch], dtype=torch.float32, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            prediction = model(batch)
        if per_clip_loss is None:
            loss = (prediction.float() - labels).square().sum()
        else:
            loss = per_clip_loss(prediction, labels).sum()
        if not torch.isfinite(loss).item():
            raise ValueError("non-finite training loss")
        loss.backward()
        pending += len(batch)
        count += len(batch)
        loss_total += loss.item()
        if pending >= effective_batch or index == len(loader):
            for parameter in params:
                if parameter.grad is not None:
                    parameter.grad.div_(pending)
            nn.utils.clip_grad_norm_(params, max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            updates += 1
    return loss_total / count, updates


@torch.inference_mode()
def infer(model, loader, device, bf16, split, seed):
    model.eval()
    rows = []
    for batch in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            values = model(batch).float().cpu().tolist()
        for sample, value in zip(batch, values, strict=True):
            if not math.isfinite(value):
                raise ValueError(f"non-finite prediction: {sample['sample_id']}")
            rows.append(dict(split=split, seed=seed, sample_id=sample["sample_id"],
                             label=sample["label"], prediction=value))
    return rows


def mae(rows):
    return sum(abs(row["prediction"] - row["label"]) for row in rows) / len(rows)


def trainable_weights(model):
    return {name: parameter.detach().cpu() for name, parameter in model.named_parameters()
            if parameter.requires_grad}


def load_weights(model, weights):
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if parameters.keys() != weights.keys():
        raise ValueError("checkpoint trainable parameters do not match the configured model")
    with torch.no_grad():
        for name, parameter in parameters.items():
            if parameter.shape != weights[name].shape:
                raise ValueError(f"checkpoint parameter shape mismatch: {name}")
            parameter.copy_(weights[name])


def save(path, value):
    with atomic_target(path) as target:
        torch.save(value, target)


def load(path):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.get("format") != 1:
        raise ValueError("unsupported checkpoint format")
    return value


def train(manifest, config, kind, seed, run_dir, device_name, resume=False):
    manifest, run_dir = Path(manifest), Path(run_dir)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    if resume and not last_path.is_file():
        raise ValueError("--resume requires last.pt in the run directory")
    if not resume and (last_path.exists() or best_path.exists()):
        raise ValueError("run directory already has a checkpoint; choose a new run directory or use --resume")
    profile = config["profile"]
    micro, effective = config["micro_batch"], config["effective_batch"]
    if micro <= 0 or effective <= 0 or effective % micro:
        raise ValueError("micro-batch must be a positive divisor of effective batch size")
    if config["epochs"] <= 0 or config["patience"] <= 0:
        raise ValueError("epochs and patience must be positive")
    rows = manifest_rows(manifest, profile)
    train_set = Clips(rows, manifest.parent, "train", kind == "tav")
    valid_set = Clips(rows, manifest.parent, "valid", kind == "tav")
    device = choose_device(device_name)
    bf16 = use_bf16(device)
    metadata = dict(format=1, config=config, model=kind, seed=seed, manifest_sha256=sha256(manifest))
    prior = load(last_path) if resume else None
    if prior is not None and (any(prior.get(key) != value for key, value in metadata.items()) or
                              prior["device"] != str(device) or prior["bf16"] != bf16):
        raise ValueError("resume configuration, manifest, seed, model or device differs from last.pt")
    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model = Regressor(kind, config).to(device)
    initial_head = model.head[-1].weight.detach().cpu().clone()
    optimizer = make_optimizer(model, config)
    scheduler = lr_schedule(optimizer, math.ceil(len(train_set) / effective) * config["epochs"],
                            profile == "smoke")
    first_epoch, history, best_mae, stale = 1, [], math.inf, 0
    if prior is not None:
        load_weights(model, prior["weights"])
        optimizer.load_state_dict(prior["optimizer"])
        scheduler.load_state_dict(prior["scheduler"])
        restore_rng(prior["rng"])
        first_epoch, history = prior["epoch"] + 1, prior["history"]
        best_mae, stale = prior["best_mae"], prior["stale"]
    initial_updates = sum(row["optimizer_steps"] for row in history)
    for epoch in range(first_epoch, config["epochs"] + 1):
        if stale >= config["patience"]:
            break
        train_loader = make_loader(train_set, micro, seed + epoch, True)
        valid_loader = make_loader(valid_set, micro, seed, False)
        mse, updates = train_epoch(model, train_loader, optimizer, scheduler, effective, device, bf16)
        validation = infer(model, valid_loader, device, bf16, "valid", seed)
        value = mae(validation)
        epoch_stats = dict(epoch=epoch, train_mse=mse, valid_mae=value, optimizer_steps=updates)
        history.append(epoch_stats)
        state = dict(**metadata, epoch=epoch, valid_mae=value, weights=trainable_weights(model))
        if value < best_mae:
            best_mae, stale = value, 0
            save(best_path, state)
        else:
            stale += 1
        save(last_path, dict(**state, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                             rng=rng_state(device), history=history, best_mae=best_mae, stale=stale,
                             device=str(device), bf16=bf16))
        print(f"{kind} epoch={epoch} train_mse={mse:.6f} valid_mae={value:.6f} updates={updates}", flush=True)
    result = dict(**metadata, device=str(device), precision="bf16" if bf16 else "float32",
                  history=history, best_valid_mae=best_mae,
                  train_samples=len(train_set), valid_samples=len(valid_set),
                  elapsed_seconds=time.perf_counter() - start,
                  total_parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  head_updated=not torch.equal(initial_head, model.head[-1].weight.detach().cpu()),
                  optimizer_steps_this_call=sum(row["optimizer_steps"] for row in history) - initial_updates)
    write_json(run_dir / "run.json", result)
    return result


def predict(checkpoint, manifest, split, output, device_name, final_eval=False):
    state = load(checkpoint)
    config, kind, seed = state["config"], state["model"], state["seed"]
    profile = config["profile"]
    if profile == "smoke" and split != "valid":
        raise ValueError("smoke predicts only the validation split")
    if split == "test" and (profile != "hpc" or not final_eval or "optimizer" in state):
        raise ValueError("test requires an HPC best checkpoint and --final-eval")
    if sha256(manifest) != state["manifest_sha256"]:
        raise ValueError("prediction manifest does not match the training checkpoint")
    rows = manifest_rows(manifest, profile)
    dataset = Clips(rows, Path(manifest).parent, split, kind == "tav")
    device = choose_device(device_name)
    model = Regressor(kind, config).to(device)
    load_weights(model, state["weights"])
    rows = infer(model, make_loader(dataset, config["micro_batch"], seed, False),
                 device, use_bf16(device), split, seed)
    write_csv(output, PREDICTION_FIELDS, rows)
    return dict(model=kind, split=split, seed=seed, n=len(rows), mae=mae(rows), output=str(output))
