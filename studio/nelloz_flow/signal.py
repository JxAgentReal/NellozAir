"""Read continuous sEMG spans and extract time-ordered muscle features."""

from bisect import bisect_left
from dataclasses import dataclass
from statistics import median
from time import sleep, time

import numpy as np

from studio_semg import BAND_HZ, FRAME_SAMPLES, PERIOD_US


HOP = 32
FEATURES = 24
MIN_MS, MAX_MS = 110, 9500
PRE_MS, POST_MS = 95, 100


class SignalError(ValueError):
    pass


class SignalPending(SignalError):
    pass


@dataclass(frozen=True)
class Span:
    start_ms: int
    samples: np.ndarray


def unix_ms():
    return round(time() * 1000)


def select_span(frames, start_ms, end_ms):
    """Map host time to the band clock, then require a single gap-free span."""
    if len(frames) < 20:
        raise SignalPending("Das Band liefert noch zu wenig aktuelle Daten.")
    nearby = [f for f in frames if start_ms - 1000 <= f[2] <= start_ms + 900]
    if len(nearby) < 20:
        raise SignalError("Zu dieser Zeit gibt es keine durchgehende Bandaufnahme.")
    offsets = sorted(frame[2] * 1000 - frame[1] for frame in nearby)
    offset = median(offsets[:max(5, len(offsets) // 6)])
    target_us = start_ms * 1000 - offset
    index = max(0, bisect_left([f[1] for f in frames], target_us) - 1)
    seq, clock, _, _ = frames[index]
    skip = max(0, round((target_us - clock) / PERIOD_US))
    if skip > FRAME_SAMPLES + 1 or clock - target_us > 2500:
        raise SignalError("Der Anfang der Bewegung fehlt. Bitte wiederholen.")
    size = round((end_ms - start_ms) * BAND_HZ / 1000)
    frame_count = (size + skip + FRAME_SAMPLES - 1) // FRAME_SAMPLES
    start, stop = index, index + frame_count
    if stop > len(frames):
        raise SignalPending("Das Ende des Messfensters wird noch empfangen.")
    previous_seq, previous_clock = seq - 1, clock - FRAME_SAMPLES * PERIOD_US
    for next_seq, next_clock, _, _ in frames[start:stop]:
        if next_seq != previous_seq + 1 or abs(next_clock - previous_clock - FRAME_SAMPLES * PERIOD_US) > 2500:
            raise SignalError("Bluetooth-Paketlücke. Bitte dieses Wort wiederholen.")
        previous_seq, previous_clock = next_seq, next_clock
    samples = np.asarray([f[3] for f in frames[start:stop]], dtype=np.uint16).reshape((-1, 8))
    return Span(start_ms, samples[skip:skip + size].copy())


def read_span(capture, start_ms, end_ms):
    if not MIN_MS <= end_ms - start_ms <= MAX_MS + PRE_MS + POST_MS:
        raise SignalError("Das Wort war zu kurz oder dauerte länger als neun Sekunden.")
    for attempt in range(7):
        try:
            return select_span(capture.snapshot(), start_ms, end_ms)
        except SignalPending:
            if attempt == 6:
                raise
            sleep(.07)


def _blocks(samples):
    centered = np.asarray(samples, dtype=np.float32)
    size = len(centered) // HOP
    return centered[:size * HOP].reshape(size, HOP, 8)


def features(samples):
    blocks = _blocks(samples)
    if len(blocks) < 4:
        raise SignalError("Zu wenige Messpunkte für ein Wort.")
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    diff = np.diff(blocks, axis=1)
    rms = np.sqrt(np.mean(centered * centered, axis=1))
    variation = np.mean(np.abs(diff), axis=1)
    turning = np.mean((diff[:, 1:] > 0) != (diff[:, :-1] > 0), axis=1)
    return np.concatenate((np.log1p(rms), np.log1p(variation), turning), axis=1)


def activity(samples):
    level = np.mean(np.abs(np.diff(_blocks(samples), axis=1)), axis=1)
    return np.log1p(level)


def noise_profile(samples):
    levels = activity(samples)
    if len(levels) < 10:
        raise SignalError("Für die Ruhekalibrierung fehlen Messdaten.")
    base = np.median(levels, axis=0)
    noise = np.median(np.abs(levels - base), axis=0)
    return base, np.maximum(.17, 2.7 * noise)


def motion_scores(samples, baseline):
    base, noise = baseline
    score = np.sort((activity(samples) - base) / noise, axis=1)
    return score[:, -3:].mean(axis=1)


def trim_motion(span, baseline, *, low=0.95):
    scores = motion_scores(span.samples, baseline)
    hits = np.where(np.convolve(scores >= low, np.ones(3), mode="same") >= 2)[0]
    if len(hits) < 3 or float(np.max(scores)) < 1.25:
        raise SignalError("Keine deutliche Wortbewegung erfasst. Halte den Arm kurz ruhig und versuche es erneut.")
    begin = max(0, (hits[0] - 6) * HOP)
    end = min(len(span.samples), (hits[-1] + 8) * HOP)
    return Span(span.start_ms + round(begin * 1000 / BAND_HZ), span.samples[begin:end])


def verify_signal(samples):
    blocks = _blocks(samples)
    if len(blocks) < 9:
        raise SignalError("Zu wenige Banddaten für das Wort.")
    rails = (samples == 0) | (samples == 65535)
    if float(rails.mean()) > .12 or int(np.sum(np.max(samples, axis=0) == np.min(samples, axis=0))) > 3:
        raise SignalError("Zu viel Übersteuerung oder mehrere flache Kanäle. Prüfe den Sitz des Bands.")
    return len(samples)
