"""Causal feature normalization, event decoding and portable streaming inference."""

from collections import deque

import numpy as np

from . import signal
from .pocket_signal import LOCAL, temporal_features


THREE = LOCAL[:3]
DELAY = 4
TARGET_WIDTH = 5
DILATIONS = (1, 2, 4, 8)
CONTEXT = 2 * sum(DILATIONS)
DIRECT_THRESHOLD, DIRECT_MARGIN = .66, .22
LIVE_MINIMUM_GAP = 14
FAST_MINIMUM_GAP = 8
REPEATED_FINGER_GAP = 18


def contact_gaps(detector):
    if detector.endswith("_switch"):
        return FAST_MINIMUM_GAP, REPEATED_FINGER_GAP
    gap = FAST_MINIMUM_GAP if detector.endswith("_125ms") else LIVE_MINIMUM_GAP
    return gap, gap


def rotate_channels(values, shift):
    """Reindex the eight electrodes consistently in each feature group."""
    grouped = values.reshape(*values.shape[:-1], -1, 8)
    return np.roll(grouped, shift, axis=-1).reshape(values.shape)


class CausalEnvelope:
    def __init__(self, quiet):
        quiet = quiet[:len(quiet) // signal.HOP * signal.HOP]
        self.baseline = np.median(temporal_features(quiet), axis=0)

    def update(self, envelope):
        centered = envelope - self.baseline
        # A contraction should not move the normalization towards its peak.
        self.baseline += .0025 * np.clip(centered, -.45, .075)
        regions = centered.reshape(2, 8)
        spatial = regions - regions.mean(axis=1, keepdims=True)
        return np.concatenate((centered, spatial.reshape(-1)))

    def batch(self, raw):
        return np.asarray([self.update(block) for block in temporal_features(raw)], dtype=np.float32)


class EventFilter:
    def __init__(self, threshold=.52, margin=.14, minimum_gap=8, same_finger_gap=None):
        self.threshold, self.margin = threshold, margin
        self.minimum_gap = minimum_gap
        self.same_finger_gap = same_finger_gap if same_finger_gap is not None else minimum_gap
        self.clear()

    def clear(self):
        self.index, self.previous, self.low, self.previous_label = -1, -self.same_finger_gap, 0, None

    def push(self, probabilities):
        self.index += 1
        label = int(np.argmax(probabilities))
        confidence = float(probabilities[label])
        margin = confidence - float(np.partition(probabilities, -2)[-2])
        if label == 0 or label >= len(THREE) or confidence < self.threshold or margin < self.margin:
            self.low += 1
            return None
        candidate = None
        gap = self.same_finger_gap if self.previous_label == label else self.minimum_gap
        if self.index >= CONTEXT and self.index - self.previous >= gap and self.low >= 2:
            candidate = {"position": self.index - DELAY, "label": THREE[label],
                         "score": confidence, "margin": margin}
            self.previous = self.index
            self.previous_label = label
        self.low = 0
        return candidate


class EventWeights:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            if data["format"].item() != "nelloz-pocket-event-v1":
                raise ValueError("Das Ereignismodell hat ein unbekanntes Format.")
            self.channel_shift = int(data["channel_shift"].item()) if "channel_shift" in data.files else 0
            self.weights = {name: data[name] for name in data.files if name not in ("format", "channel_shift")}

    def streaming(self):
        return EventLayer(self.weights, self.channel_shift)


class EventLayer:
    def __init__(self, weights, channel_shift=0):
        self.weights = weights
        self.channel_shift = channel_shift
        self.states = [deque(maxlen=2 * dilation) for dilation in DILATIONS]
        self.empty = np.zeros(32, dtype=np.float32)

    def clear(self):
        for state in self.states:
            state.clear()

    def push(self, envelope):
        w = self.weights
        if self.channel_shift:
            envelope = rotate_channels(envelope, self.channel_shift)
        scaled = (envelope - w["mean"]) / w["scale"]
        row = np.maximum(0, w["stem.weight"][:, :, 0] @ scaled + w["stem.bias"])
        for i, (state, dilation) in enumerate(zip(self.states, DILATIONS, strict=True)):
            kernel = w[f"layers.{i}.weight"]
            bias = w[f"layers.{i}.bias"]
            oldest = state[-2 * dilation] if len(state) >= 2 * dilation else self.empty
            mid = state[-dilation] if len(state) >= dilation else self.empty
            conv = kernel[:, :, 0] @ oldest + kernel[:, :, 1] @ mid + kernel[:, :, 2] @ row + bias
            state.append(row)
            row = row + np.maximum(0, conv)
        logits = w["head.weight"][:, :, 0] @ row + w["head.bias"]
        p = np.exp(logits - logits.max())
        return p / p.sum()


class EventGate:
    def __init__(self, quiet, model, threshold, margin, minimum_gap=8, same_finger_gap=None):
        self.envelope = CausalEnvelope(quiet)
        self.layer = model.streaming()
        self.filter = EventFilter(threshold, margin, minimum_gap, same_finger_gap)

    def clear(self):
        self.layer.clear()
        self.filter.clear()

    def probabilities(self, block):
        envelope = self.envelope.update(temporal_features(block)[0])
        return self.layer.push(envelope)

    def push(self, block):
        return self.filter.push(self.probabilities(block))
