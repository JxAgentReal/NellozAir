"""NumPy inference and compatible feature extraction for the local pocket model."""

import numpy as np


MIN_SAMPLES = 480
LOCAL = ("rest", "index", "middle", "ring", "little")


def temporal_features(samples):
    """Keep the per-channel envelope through onset and release."""
    data = np.asarray(samples, dtype=np.float32).reshape(-1, 32, samples.shape[-1])
    ac = data - data.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(ac ** 2, axis=1))
    variation = np.mean(np.abs(np.diff(ac, axis=1)), axis=1)
    return np.concatenate((np.log1p(rms), np.log1p(variation)), axis=1)


def fit_window(blocks):
    raw = np.concatenate(blocks)
    if len(raw) >= MIN_SAMPLES:
        return raw[:MIN_SAMPLES]
    return np.pad(raw, ((0, MIN_SAMPLES - len(raw)), (0, 0)), mode="edge")


def decision(confidence, labels):
    second, best = np.argsort(confidence)[-2:]
    score = float(confidence[best])
    margin = score - float(confidence[second])
    label = labels[best] if score >= .62 and margin >= .20 else "uncertain"
    return {"label": label, "score": score, "margin": margin}


class PocketModel:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.labels = tuple(data["labels"])
            if self.labels not in (LOCAL, LOCAL[:3]) or data["format"].item() != "nelloz-pocket-tcn-v1":
                raise ValueError("Das Pocket-Modell hat ein unbekanntes Format.")
            self.weights = {name: data[name] for name in data.files if name not in ("labels", "format")}

    def predict(self, raw):
        weights = self.weights
        x = (temporal_features(raw) - weights["mean"]) / weights["scale"]
        x = np.maximum(0, x @ weights["project.weight"][:, :, 0].T + weights["project.bias"])
        for i, dilation in enumerate((1, 2, 4)):
            kernel = weights[f"blocks.{i}.weight"]
            bias = weights[f"blocks.{i}.bias"]
            length = len(x)
            padded = np.pad(x, ((2 * dilation, 0), (0, 0)))
            update = sum(padded[j * dilation:j * dilation + length] @ kernel[:, :, j].T for j in range(3))
            x += np.maximum(0, update + bias)
        logits = np.concatenate((x.mean(axis=0), x.max(axis=0))) @ weights["head.weight"].T + weights["head.bias"]
        confidence = np.exp(logits - logits.max())
        confidence /= confidence.sum()
        return confidence

    def classify(self, raw):
        return decision(self.predict(raw), self.labels)

    def classify_windows(self, windows):
        return decision(np.mean([self.predict(raw) for raw in windows], axis=0), self.labels)
