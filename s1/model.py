"""S1 三条主导路径与同条件拼接基线。"""
import math
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoFeatureExtractor, AutoImageProcessor, AutoTokenizer

from s0.data import FRAME_COUNT, IMAGE_SIZE, SAMPLE_RATE
from s0.model import _load, _masked_mean, _options


def padded(sequences):
    values = pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor([len(seq) for seq in sequences], device=values.device)
    return values, torch.arange(values.size(1), device=values.device) < lengths[:, None]


def compress_audio(sequence, limit):
    if len(sequence) <= limit:
        return sequence.float()
    return torch.stack([part.float().mean(0) for part in sequence.tensor_split(limit)])


def regression_head(width, config):
    hidden = config["regression_hidden_dim"]
    return nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                         nn.Dropout(config["dropout"]), nn.Linear(hidden, 1))


class DominantPath(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["projection_dim"]
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(width, config["attention_heads"],
                                  dropout=config["dropout"], batch_first=True)
            for _ in range(2)
        ])
        self.dropout = nn.Dropout(config["dropout"])
        self.norm = nn.LayerNorm(width)
        self.head = regression_head(width, config)

    def forward(self, primary, others):
        query, valid = primary
        contexts = []
        for layer, (source, mask) in zip(self.attention, others, strict=True):
            context, _ = layer(query, source, source, key_padding_mask=~mask, need_weights=False)
            contexts.append(context)
        enhanced = self.norm(query + self.dropout(contexts[0] + contexts[1]))
        enhanced = enhanced.masked_fill(~valid.unsqueeze(-1), 0)
        return self.head(_masked_mean(enhanced, valid)).squeeze(-1)


def masked_rms_norm(values, valid):
    values = values.float().masked_fill(~valid.unsqueeze(-1), 0)
    return values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)


class V2CPath(DominantPath):
    def __init__(self, config):
        super().__init__(config)
        width = config["projection_dim"]
        self.bottlenecks = nn.ModuleList([
            nn.Sequential(nn.Linear(width, 32), nn.GELU(), nn.Linear(32, width))
            for _ in self.attention
        ])

    def components(self, primary, others):
        query, valid = primary
        query = query.masked_fill(~valid.unsqueeze(-1), 0)
        contexts = []
        for layer, bottleneck, (source, mask) in zip(
                self.attention, self.bottlenecks, others, strict=True):
            source = bottleneck(source.masked_fill(~mask.unsqueeze(-1), 0))
            context, _ = layer(query, source, source, key_padding_mask=~mask, need_weights=False)
            contexts.append(context)
        return query, contexts

    def merge(self, query, contexts, valid, keep):
        primary = masked_rms_norm(query, valid)
        first, second = (masked_rms_norm(context, valid) for context in contexts)
        auxiliary = (first.masked_fill(~keep[:, 0, None, None], 0)
                     + second.masked_fill(~keep[:, 1, None, None], 0)) * 0.25
        return primary, auxiliary

    def forward(self, primary, others):
        _, valid = primary
        query, contexts = self.components(primary, others)
        keep = (torch.rand((len(query), 2), device=query.device) >= 0.30 if self.training
                else torch.ones((len(query), 2), device=query.device, dtype=torch.bool))
        main, auxiliary = self.merge(query, contexts, valid, keep)
        enhanced = self.norm(main + auxiliary).masked_fill(~valid.unsqueeze(-1), 0)
        return self.head(_masked_mean(enhanced, valid)).squeeze(-1)


class S1Regressor(nn.Module):
    """输出 [batch, 3]（T、A、V 顺序）或 [batch, 1]（独立拼接对照）。"""

    def __init__(self, kind, config):
        super().__init__()
        if kind not in ("paths", "concat"):
            raise ValueError(f"unknown S1 model: {kind}")
        self.kind = kind
        self.inputs = config["inputs"]
        vision = self.inputs["vision"]
        if (self.inputs["audio"]["sample_rate"], vision["max_frames"], vision["image_size"]) != (
                SAMPLE_RATE, FRAME_COUNT, IMAGE_SIZE):
            raise ValueError("input settings incompatible with S0 preprocessing")
        model = config["model"]
        variant = model.get("path_variant", "v1")
        if variant not in ("v1", "v2c") or (variant == "v2c" and kind != "paths"):
            raise ValueError(f"incompatible path variant: {variant}, {kind}")
        specs = config["backbones"]
        text, audio, image = (specs[name] for name in ("text", "audio", "vision"))
        self.tokenizer = AutoTokenizer.from_pretrained(text["id"], **_options(text))
        self.audio_processor = AutoFeatureExtractor.from_pretrained(audio["id"], **_options(audio))
        self.image_processor = AutoImageProcessor.from_pretrained(image["id"], use_fast=False, **_options(image))
        self.text = _load(text)
        self.audio = _load(audio, audio=True)
        self.vision = _load(image)
        self.train_text = model["train_text"]
        self.text.requires_grad_(self.train_text)
        self.av_layers = model["av_layers"]
        for backbone, blocks in self.av_blocks():
            if not 0 <= self.av_layers <= len(blocks):
                raise ValueError("invalid number of trainable blocks")
            backbone.requires_grad_(False)
            for block in list(blocks)[len(blocks) - self.av_layers:]:
                block.requires_grad_(True)

        width = model["projection_dim"]
        self.projections = nn.ModuleList()
        for backbone in (self.text, self.audio, self.vision):
            size = backbone.config.hidden_size
            self.projections.append(nn.Sequential(nn.LayerNorm(size), nn.Linear(size, width), nn.GELU()))
        if kind == "paths":
            path_type = V2CPath if variant == "v2c" else DominantPath
            self.paths = nn.ModuleList([path_type(model) for _ in range(3)])
        else:
            self.head = regression_head(width * 3, model)
        self.train()

    def av_blocks(self):
        return ((self.audio, self.audio.encoder.layers), (self.vision, self.vision.encoder.layer))

    def train(self, mode=True):
        super().train(mode)
        self.text.train(mode and self.train_text)
        for backbone, blocks in self.av_blocks():
            backbone.eval()
            for block in blocks:
                if next(block.parameters()).requires_grad:
                    block.train(mode)
        return self

    def encode_text(self, samples, device):
        inputs = self.tokenizer([sample["text"] for sample in samples], padding=True, truncation=True,
                                max_length=self.inputs["text"]["max_tokens"],
                                return_special_tokens_mask=True, return_tensors="pt").to(device)
        valid = inputs["attention_mask"].bool() & ~inputs.pop("special_tokens_mask").bool()
        return self.text(**inputs).last_hidden_state, valid

    def encode_audio(self, samples, device):
        audio = self.inputs["audio"]
        window_size = audio["max_window_seconds"] * SAMPLE_RATE
        groups = defaultdict(list)
        counts = []
        windows = []
        for sample in samples:
            wave = sample["audio"]
            count = math.ceil(len(wave) / window_size)
            counts.append(count)
            for window in np.array_split(wave, count):
                groups[len(window)].append(len(windows))
                windows.append(window)

        # 仅合批等长波形，保留原始窗序以便跨窗池化。
        encoded = [None] * len(windows)
        for length, indices in groups.items():
            inputs = self.audio_processor([windows[i] for i in indices], sampling_rate=SAMPLE_RATE,
                                          return_tensors="pt").to(device)
            hidden = self.audio(**inputs).last_hidden_state
            for kernel, stride in zip(self.audio.config.conv_kernel, self.audio.config.conv_stride):
                length = (length - kernel) // stride + 1
            if hidden.size(1) != length:
                raise ValueError("unexpected WavLM sequence length")
            for index, features in zip(indices, hidden, strict=True):
                encoded[index] = features
        clips = []
        start = 0
        for count in counts:
            sequence = torch.cat(encoded[start:start + count])
            clips.append(compress_audio(sequence, audio["max_temporal_tokens"]))
            start += count
        return padded(clips)

    def encode_vision(self, samples, device):
        sizes = [len(sample["frames"]) for sample in samples]
        images = [frame for sample in samples for frame in sample["frames"]]
        pixels = self.image_processor(images, do_resize=False, return_tensors="pt").pixel_values.to(device)
        cls = self.vision(pixel_values=pixels).last_hidden_state[:, 0]
        return padded(cls.split(sizes))

    def encode(self, samples):
        device = next(self.parameters()).device
        sequences = []
        encoders = (self.encode_text, self.encode_audio, self.encode_vision)
        for encoder, project in zip(encoders, self.projections, strict=True):
            hidden, valid = encoder(samples, device)
            if not valid.any(dim=1).all():
                raise ValueError("empty modality sequence")
            sequences.append((project(hidden), valid))
        return sequences

    def forward(self, samples):
        return self.predict_projected(self.encode(samples))

    def predict_projected(self, sequences):
        if self.kind == "concat":
            pooled = [_masked_mean(values, valid) for values, valid in sequences]
            return self.head(torch.cat(pooled, dim=1))
        predictions = []
        for index, path in enumerate(self.paths):
            others = sequences[:index] + sequences[index + 1:]
            predictions.append(path(sequences[index], others))
        return torch.stack(predictions, dim=1)


def regression_loss(predictions, labels):
    if labels.shape != (predictions.size(0),) or predictions.ndim != 2:
        raise ValueError("expected one label per clip and one column per path")
    return (predictions.float() - labels.float()[:, None]).square().mean(dim=1)
