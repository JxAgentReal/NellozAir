"""Fit finger-contact templates directly from a short local calibration."""

import numpy as np

from .pocket_event_signal import DELAY, THREE


POOL_RADIUS = 2
PEAK_SEARCH = 5


def pooled(signals):
    padded = np.pad(signals, ((POOL_RADIUS, POOL_RADIUS), (0, 0)), mode="edge")
    total = sum(padded[i:i + len(signals)] for i in range(2 * POOL_RADIUS + 1))
    return total / (2 * POOL_RADIUS + 1)


def example(signals, cue):
    """Keep the peak's spatial pattern and an explicit quiet example."""
    if cue.label == "rest":
        position = cue.onset
    else:
        start = max(cue.cut, cue.onset - 1)
        stop = min(cue.stop + 1, len(signals), cue.onset + PEAK_SEARCH)
        if stop <= start:
            return None
        energy = np.sort(signals[start:stop, :8], axis=1)[:, -3:].mean(axis=1)
        position = start + int(energy.argmax())
    return signals[position] if 0 <= position < len(signals) else None


class ContactTemplates:
    def __init__(self, centered, scale):
        self.centered = centered
        self.scale = scale

    @classmethod
    def fit(cls, sequences):
        values = {label: [] for label in THREE}
        cache = {}
        for sequence in sequences:
            key = id(sequence.signals)
            if key not in cache:
                cache[key] = pooled(sequence.signals)
            for cue in sequence.cues:
                if cue.label in values and (vector := example(cache[key], cue)) is not None:
                    values[cue.label].append(vector)
        if any(len(part) < 3 for part in values.values()):
            raise ValueError("Für Gestenvorlagen fehlen Kalibriersignale mindestens einer Klasse.")
        batches = [np.stack(values[label]) for label in THREE]
        center = np.stack([batch.mean(axis=0) for batch in batches])
        variance = np.mean([batch.var(axis=0) for batch in batches], axis=0)
        group_floor = np.repeat(variance.reshape(-1, 8).mean(axis=1), 8)
        scale = np.sqrt(.65 * variance + .35 * group_floor + .065)
        return cls(center, scale)

    def probabilities(self, signals):
        features = pooled(signals)
        distances = (((features[:, None, :] - self.centered[None, :, :]) / self.scale) ** 2).mean(axis=2)
        # A low score far from both contact templates votes for rest.
        activity = np.minimum(distances[:, 0], np.maximum(.60, distances[:, 1:].min(axis=1) - .30))
        distances[:, 0] = activity
        logits = -(distances - distances.min(axis=1, keepdims=True)) / .23
        likelihood = np.exp(logits)
        likelihood /= likelihood.sum(axis=1, keepdims=True)
        early = np.repeat(np.array([[1., 0., 0.]], dtype=np.float32), DELAY, axis=0)
        # Match the input interface of the existing time-aligned event scoring.
        return np.concatenate((early, likelihood))[:len(likelihood)]
