"""评价时在共享投影上进行配对的单模态干预。"""

import hashlib

import torch

from .model import V2CPath, masked_rms_norm

NORM_FIELDS = ("primary_raw", "aux1_raw", "aux2_raw", "primary_norm",
               "aux1_norm", "aux2_norm", "combined_aux", "rho")


def perturb(values, valid, sample_ids, modality):
    # 每条片段单独固定方向，不受合批、顺序或其他序列的填充长度影响。
    result = values.clone()
    for i, sample_id in enumerate(sample_ids):
        digest = hashlib.sha256(f"42/{modality}/{sample_id}".encode()).digest()
        rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
        original = values[i, valid[i]].float()
        noise = torch.randn(original.shape, generator=rng).to(values.device)
        delta = noise * (original.norm() / noise.norm().clamp_min(1e-12))
        result[i, valid[i]] = (original + delta).to(values.dtype)
    return result


@torch.inference_mode()
def measure(model, samples):
    if model.training or model.kind != "paths":
        raise ValueError("intervention requires frozen paths in eval mode")
    sequences = model.encode(samples)
    baseline = model.predict_projected(sequences).float()
    labels = baseline.new_tensor([sample["label"] for sample in samples])[:, None]
    errors = (baseline - labels).abs()
    ids = [sample["sample_id"] for sample in samples]
    masks, perturbations = [], []
    for i, (values, valid) in enumerate(sequences):
        for output, changed in (
                (masks, values.masked_fill(valid.unsqueeze(-1), 0)),
                (perturbations, perturb(values, valid, ids, i))):
            modified = list(sequences)
            modified[i] = changed, valid
            prediction = model.predict_projected(modified).float()
            output.append(torch.stack(((prediction - baseline).abs(),
                                       (prediction - labels).abs() - errors), dim=-1))
    effects = torch.stack((torch.stack(masks, dim=2), torch.stack(perturbations, dim=2)), dim=1)
    norms = norm_diagnostics(model, sequences) if isinstance(model.paths[0], V2CPath) else None
    return baseline, effects, norms


@torch.inference_mode()
def norm_diagnostics(model, sequences):
    result = []
    for i, path in enumerate(model.paths):
        primary = sequences[i]
        valid = primary[1]
        query, contexts = path.components(primary, sequences[:i] + sequences[i + 1:])
        keep = valid.new_ones((len(query), 2))

        def rms(values):
            squares = values.float().square().mean(-1).masked_fill(~valid, 0)
            return (squares.sum(1) / valid.sum(1)).sqrt()

        main, auxiliary = path.merge(query, contexts, valid, keep)
        normalized_contexts = [masked_rms_norm(x, valid) for x in contexts]
        main_rms = rms(main)
        aux_rms = rms(auxiliary)
        result.append(torch.stack((rms(query), *(rms(x) for x in contexts),
                                   main_rms, *(rms(x) for x in normalized_contexts), aux_rms,
                                   aux_rms / main_rms.masked_fill(main_rms == 0, torch.nan)), dim=1))
    return torch.stack(result, dim=1)


def summarize(effects, norms):
    """每格按片段等权。行是路径，列是被干预模态，两轴均按 T/A/V 排列。"""
    if not torch.isfinite(effects).all():
        raise ValueError("nonfinite intervention effects")
    report = {"paths": list("TAV"), "modalities": list("TAV")}
    for name, matrix in zip(("mask", "noise"), effects.double().mean(0), strict=True):
        report[name] = dict(abs_change=matrix[..., 0].tolist(), mae_delta=matrix[..., 1].tolist())
    if norms is not None:
        zero = norms[..., 3] == 0
        if (not torch.isfinite(norms[..., :-1]).all() or not torch.isfinite(norms[..., -1][~zero]).all()
                or not torch.isnan(norms[..., -1][zero]).all()):
            raise ValueError("invalid RMS diagnostics")
        report["zero_primary_count"] = zero.sum(0).tolist()
        report["mean_rms"] = {
            key: [None if torch.isnan(v) else v.item() for v in column]
            for key, column in zip(NORM_FIELDS, norms.double().nanmean(0).T, strict=True)
        }
    return report
