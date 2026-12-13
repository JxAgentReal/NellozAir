"""emg2qwerty TDS backbone and supervised transfer for local H-start recordings."""

import importlib.util
import string
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .prompts import ALPHABET


NATIVE_KEYS = tuple(string.ascii_letters + string.digits + string.punctuation) + (
    "Key.backspace", "Key.enter", "Key.space", "Key.shift")
FLOW_CHARS = " " + ALPHABET


def published_modules(reference):
    spec = importlib.util.spec_from_file_location("published_emg2qwerty_modules", reference / "modules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Backbone(nn.Module):
    def __init__(self, reference):
        super().__init__()
        official = published_modules(reference)
        self.encoder = nn.Sequential(
            official.SpectrogramNorm(channels=32),
            official.MultiBandRotationInvariantMLP(in_features=528, mlp_features=[384], num_bands=2),
            nn.Flatten(start_dim=2),
            official.TDSConvEncoder(num_features=768, block_channels=[24] * 4, kernel_width=32),
        )
        self.native = nn.Linear(768, len(NATIVE_KEYS) + 1)
        self.register_buffer("window", torch.hann_window(64), persistent=False)

    def forward(self, samples):
        batch, size, channels = samples.shape
        if channels != 32:
            raise ValueError("emg2qwerty benötigt zwei Bänder mit je 16 Kanälen.")
        values = samples.transpose(1, 2).reshape(batch * channels, size)
        spec = torch.stft(values, 64, hop_length=16, window=self.window,
                          center=False, return_complex=True)
        power = spec.abs().square() / self.window.square().sum()
        features = (power + 1e-6).log10().reshape(batch, 2, 16, 33, -1).permute(4, 0, 1, 2, 3)
        return self.encoder(features)

    def load_published(self, path):
        from collections import defaultdict
        from typing import Any
        from omegaconf.base import ContainerMetadata, Metadata
        from omegaconf.dictconfig import DictConfig
        from omegaconf.listconfig import ListConfig
        from omegaconf.nodes import AnyNode

        with torch.serialization.safe_globals([defaultdict, Any, ContainerMetadata, Metadata,
                                               DictConfig, ListConfig, AnyNode, dict, list, int]):
            package = torch.load(path, map_location="cpu", weights_only=True)
        state = package["state_dict"]
        keys = self.encoder.state_dict()
        self.encoder.load_state_dict({key: state["model." + key] for key in keys}, strict=True)
        self.native.load_state_dict({key: state["model.4." + key] for key in ("weight", "bias")}, strict=True)


class FlowHead(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.adapter = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 64), nn.GELU(), nn.Linear(64, 768))
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)
        self.labels = nn.Linear(768, len(FLOW_CHARS))
        with torch.no_grad():
            for i, char in enumerate(FLOW_CHARS):
                if i == 0:
                    old_id = len(NATIVE_KEYS)
                elif char in NATIVE_KEYS:
                    old_id = NATIVE_KEYS.index(char)
                else:
                    continue
                self.labels.weight[i].copy_(native.weight[old_id])
                self.labels.bias[i].copy_(native.bias[old_id])

    def forward(self, features):
        return self.labels(features + self.adapter(features)).log_softmax(dim=-1)


def adapt_wrist(samples, sample_hz, raw_adc=False):
    """Map recorded channels to a single official wrist input and pad context."""
    data = np.asarray(samples, dtype=np.float32)
    if data.shape[1] == 8:
        data = np.repeat(data, 2, axis=1)
    if data.shape[1] != 16:
        raise ValueError("Erwartet 8 oder 16 gemessene Kanäle.")
    if raw_adc:
        data = data - np.median(data, axis=0)
        rms = np.sqrt(np.mean(data ** 2))
        data = data * (35 / max(float(rms), 1.0))
    if sample_hz != 2000:
        new_size = max(64, round(len(data) * 2000 / sample_hz))
        indices = np.linspace(0, len(data) - 1, new_size)
        data = np.stack([np.interp(indices, np.arange(len(data)), ch) for ch in data.T], axis=1).astype(np.float32)
    data = np.concatenate((np.zeros_like(data), data), axis=1)
    return np.pad(data, ((992, 992), (0, 0)))


def atomic_save(payload, path):
    path = Path(path)
    scratch = path.with_suffix(".pending")
    torch.save(payload, scratch)
    scratch.replace(path)


def ctc_loss(log_probs, labels, blank):
    steps = log_probs.shape[0]
    target = torch.tensor(labels, dtype=torch.long, device=log_probs.device)
    return F.ctc_loss(log_probs, target, [steps], [len(labels)], blank=blank, zero_infinity=True)
