"""Optional streaming inference for a locally adapted EMG model."""

from collections import deque
import math

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.special import erf


RATE = 2048
CHANNELS = 8
BIN_SAMPLES = 131
CONTEXT = 5
POSES = ("rest", "fist", "open", "other")
FILTERS = tuple(butter(2, band, fs=RATE, btype="bandpass", output="sos").astype(np.float32)
                for band in ((18, 45), (45, 85)))


class TransferProfile:
    def __init__(self, path):
        sizes = {"reference": (2, 8), "threshold": (), "margin": (),
                 "encoder.0.weight": (48, 18), "encoder.0.bias": (48,),
                 "encoder.1.weight": (48,), "encoder.1.bias": (48,),
                 "encoder.3.weight": (48, 48), "encoder.3.bias": (48,),
                 "temporal.0.weight": (64, 144), "temporal.0.bias": (64,),
                 "temporal.1.weight": (64,), "temporal.1.bias": (64,),
                 "temporal.4.weight": (32, 64), "temporal.4.bias": (32,),
                 "classifier.weight": (4, 32), "classifier.bias": (4,)}
        try:
            with np.load(path, allow_pickle=False) as archive:
                if int(archive["version"]) != 1:
                    raise ValueError
                self.weights = {name: np.asarray(archive[name], dtype=np.float32) for name in sizes}
            for name, shape in sizes.items():
                values = self.weights[name]
                if values.shape != shape or not np.isfinite(values).all():
                    raise ValueError
            self.reference = self.weights["reference"]
            self.threshold = float(self.weights["threshold"])
            self.margin = float(self.weights["margin"])
            if not (0 < self.threshold < 1 and 0 <= self.margin < 1):
                raise ValueError
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise ValueError("Das EMG-Transferprofil ist ungültig.") from exc

    def extractor(self):
        return StreamingFeatures(self.reference)

    def linear(self, name, values):
        return values @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def layer_norm(self, name, values):
        centered = values - values.mean(axis=-1, keepdims=True)
        scaled = centered / np.sqrt(np.mean(centered * centered, axis=-1, keepdims=True) + 1e-5)
        return scaled * self.weights[name + ".weight"] + self.weights[name + ".bias"]

    def logits(self, window):
        flat = window.reshape(CONTEXT, 16)
        inputs = np.concatenate((flat, flat.mean(axis=-1, keepdims=True), flat.max(axis=-1, keepdims=True)), axis=-1)
        embedded = self.linear("encoder.0", inputs)
        embedded = gelu(self.layer_norm("encoder.1", embedded))
        embedded = gelu(self.linear("encoder.3", embedded))
        temporal = np.concatenate((embedded[-1], embedded.mean(axis=0),
                                   embedded[-2:].mean(axis=0) - embedded[:2].mean(axis=0)))
        temporal = gelu(self.layer_norm("temporal.1", self.linear("temporal.0", temporal)))
        temporal = gelu(self.linear("temporal.4", temporal))
        return self.linear("classifier", temporal)

    def classify(self, values):
        scores = self.logits(values)
        first, second = np.argsort(scores)[-2:][::-1]
        if first == 0:
            return "rest"
        if first == 3:
            return None
        probability = np.exp(scores - scores[first])
        probability /= probability.sum()
        if probability[first] < self.threshold or probability[first] - probability[second] < self.margin:
            return None
        return POSES[first]


def gelu(values):
    return .5 * values * (1 + erf(values / math.sqrt(2)))


class StreamingFeatures:
    def __init__(self, reference, *, coefficients=FILTERS, context=CONTEXT, clip_features=True):
        self.reference = reference
        self.coefficients = coefficients
        self.context = context
        self.clip_features = clip_features
        self.buffer = np.empty((BIN_SAMPLES + 15, CHANNELS), dtype=np.float32)
        self.history = deque(maxlen=context)
        self.clear()

    def clear(self):
        self.sequence = None
        self.offset = None
        self.used = 0
        self.history.clear()
        self.states = [np.zeros((len(filter_sos), 2, CHANNELS), dtype=np.float32)
                       for filter_sos in self.coefficients]

    def feed(self, event):
        sequence = event.get("sequence")
        values = event.get("values")
        if type(sequence) is not int or not isinstance(values, (tuple, list)) or len(values) != 16 * CHANNELS:
            self.clear()
            return None
        if self.sequence is not None and sequence != self.sequence + 1:
            self.clear()
        self.sequence = sequence
        values = np.asarray(values, dtype=np.float32).reshape(16, CHANNELS)
        if self.offset is None:
            self.offset = values[0].copy()
        self.buffer[self.used:self.used + 16] = values - self.offset
        self.used += 16
        if self.used < BIN_SAMPLES:
            return None
        signal = self.buffer[:BIN_SAMPLES]
        levels = []
        for i, coefficients in enumerate(self.coefficients):
            filtered, self.states[i] = sosfilt(coefficients, signal, axis=0, zi=self.states[i])
            energy = np.mean(filtered * filtered, axis=0)
            levels.append(.5 * np.log10(np.maximum(energy, 1e-20)))
        self.used -= BIN_SAMPLES
        self.buffer[:self.used] = self.buffer[BIN_SAMPLES:BIN_SAMPLES + self.used]
        features = np.asarray(levels) - self.reference
        if self.clip_features:
            features = np.clip(features, -1.5, 2.8)
        self.history.append(features)
        return np.stack(self.history) if len(self.history) == self.context else None
