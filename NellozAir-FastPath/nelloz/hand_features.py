"""Shared spectral representation for public training and live hand decoding."""

import numpy as np
from scipy.signal import butter, sosfilt


BANDS = ((18, 45), (45, 85), (85, 155), (155, 275), (275, 420))
CONTEXT = 7
BIN_SECONDS = .064


def filters(rate):
    return tuple(butter(2, band, fs=rate, btype="bandpass", output="sos").astype(np.float32)
                 for band in BANDS)


def trace(samples, rate):
    size = round(rate * BIN_SECONDS)
    count = len(samples) // size
    data = np.asarray(samples[:count * size], dtype=np.float32)
    if not len(data):
        return np.empty((0, len(BANDS), samples.shape[1]), dtype=np.float32)
    data = data - data[0]
    return np.stack([.5 * np.log10(np.maximum(np.mean(
        sosfilt(coefficients, data, axis=0).reshape(count, size, data.shape[1]) ** 2, axis=1), 1e-20))
                     for coefficients in filters(rate)], axis=1)


def model_input(levels):
    # Retain absolute changes relative to rest and expose the electrode
    # pattern separately from session-wide changes in grip intensity.
    centered = levels - np.mean(levels, axis=-1, keepdims=True)
    return np.concatenate((levels.reshape(*levels.shape[:-3], -1),
                           centered.reshape(*levels.shape[:-3], -1)), axis=-1)


def recent_activity(levels):
    """Peak average positive EMG level across the three most recent bins."""
    recent = np.asarray(levels[..., -3:, :, :], dtype=np.float32)
    return np.maximum(recent, 0).mean(axis=(-2, -1)).max(axis=-1)
