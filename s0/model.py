import math
import os

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoFeatureExtractor, AutoImageProcessor, AutoModel, AutoTokenizer

from .data import SAMPLE_RATE


def _options(spec):
    return dict(revision=spec["revision"], token=False, local_files_only=os.getenv("HF_HUB_OFFLINE") == "1")


def _load(spec, audio=False):
    config = AutoConfig.from_pretrained(spec["id"], **_options(spec))
    if audio:
        config.apply_spec_augment = False
        config.layerdrop = 0.0
    kwargs = {} if audio else {"add_pooling_layer": False}
    return AutoModel.from_pretrained(spec["id"], config=config, use_safetensors=spec["safetensors"],
                                     **_options(spec), **kwargs)


def _project(hidden):
    return nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 128), nn.GELU())


def _masked_mean(hidden, valid):
    lengths = valid.sum(dim=1, keepdim=True)
    if (lengths == 0).any().item():
        raise ValueError("empty sequence after applying the pooling mask")
    return (hidden.float() * valid.unsqueeze(-1)).sum(dim=1) / lengths


def audio_windows(samples):
    return np.array_split(samples, math.ceil(len(samples) / (10 * SAMPLE_RATE)))


class Regressor(nn.Module):
    def __init__(self, kind, config):
        super().__init__()
        self.kind = kind
        specs = config["backbones"]
        self.train_text = config["train_text"]
        self.tokenizer = AutoTokenizer.from_pretrained(specs["text"]["id"], **_options(specs["text"]))
        self.text = _load(specs["text"])
        self.text.requires_grad_(self.train_text)
        self.text_projection = _project(self.text.config.hidden_size)
        self.av_layers = config["av_layers"]
        if kind == "tav":
            audio, vision = specs["audio"], specs["vision"]
            self.audio_processor = AutoFeatureExtractor.from_pretrained(audio["id"], **_options(audio))
            self.vision_processor = AutoImageProcessor.from_pretrained(vision["id"], use_fast=False, **_options(vision))
            self.audio = _load(audio, audio=True)
            self.vision = _load(vision)
            self.audio_projection = _project(self.audio.config.hidden_size)
            self.vision_projection = _project(self.vision.config.hidden_size)
            for backbone in (self.audio, self.vision):
                backbone.requires_grad_(False)
            if self.av_layers:
                for blocks in self._adapted_blocks():
                    blocks.requires_grad_(True)
        self.head = nn.Sequential(nn.Linear(384 if kind == "tav" else 128, 128),
                                  nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
        self.train()

    def _adapted_blocks(self):
        return (self.audio.encoder.layers[-self.av_layers:],
                self.vision.encoder.layer[-self.av_layers:])

    def train(self, mode=True):
        super().train(mode)
        self.text.train(mode and self.train_text)
        if self.kind == "tav":
            self.audio.eval()
            self.vision.eval()
            if mode and self.av_layers:
                for blocks in self._adapted_blocks():
                    blocks.train()
        return self

    def _text(self, samples, device):
        inputs = self.tokenizer([sample["text"] for sample in samples], padding=True, truncation=True,
                                max_length=128, return_special_tokens_mask=True, return_tensors="pt").to(device)
        valid = inputs["attention_mask"].bool() & ~inputs.pop("special_tokens_mask").bool()
        return self.text_projection(_masked_mean(self.text(**inputs).last_hidden_state, valid))

    def _audio(self, samples, device):
        pooled = []
        for sample in samples:
            windows = audio_windows(sample["audio"])
            inputs = self.audio_processor(windows, padding=True, sampling_rate=SAMPLE_RATE,
                                          return_attention_mask=True, return_tensors="pt").to(device)
            hidden = self.audio(**inputs).last_hidden_state
            duration = inputs["attention_mask"].sum(dim=1)
            lengths = duration
            for kernel, stride in zip(self.audio.config.conv_kernel, self.audio.config.conv_stride):
                lengths = (lengths - kernel) // stride + 1
            valid = torch.arange(hidden.shape[1], device=device)[None, :] < lengths[:, None]
            vectors = _masked_mean(hidden, valid)
            pooled.append((vectors * duration[:, None]).sum(dim=0) / duration.sum())
        return self.audio_projection(torch.stack(pooled))

    def _vision(self, samples, device):
        sizes = [len(sample["frames"]) for sample in samples]
        images = [frame for sample in samples for frame in sample["frames"]]
        pixels = self.vision_processor(images, do_resize=False, return_tensors="pt").pixel_values.to(device)
        cls = self.vision(pixel_values=pixels).last_hidden_state[:, 0, :].float()
        return self.vision_projection(torch.stack([clip.mean(dim=0) for clip in cls.split(sizes)]))

    def forward(self, samples):
        device = self.head[0].weight.device
        text = self._text(samples, device)
        if self.kind == "tav":
            text = torch.cat((text, self._audio(samples, device), self._vision(samples, device)), dim=1)
        return self.head(text).squeeze(-1)
