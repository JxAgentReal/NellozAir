"""A seven-beat phrase code using single-finger contacts and rests."""

import numpy as np

from . import pocket_clocked


BEATS = 7
PILOT = ("rest", "index", "rest", "index", "rest", "index", "rest", "rest")
DEFAULT_THRESHOLD = .60
CONFIRM_THRESHOLD = .50
CODES = tuple(tuple(int((beat - phase) % BEATS in (0, 1, 3)) for beat in range(BEATS))
              for phase in range(BEATS))
WORDS = np.asarray((*CODES, (0,) * BEATS))


def catalog(language, *, pilot=True):
    phrases = pocket_clocked.phrase_entries(language)
    prefix = "one-pilot-" if pilot else "one-"
    return [{**entry, "pattern": prefix + entry["pattern"],
             "cues": tuple("index" if mark else "rest" for mark in code)}
            for entry, code in zip(phrases, CODES)]


def decode(activity, *, exact=False, threshold=DEFAULT_THRESHOLD):
    """Return a known phrase index or -1. Includes explicit silence and a reserved code."""
    activity = np.asarray(activity)
    if activity.shape[-1] != BEATS:
        raise ValueError("Für dieses Phrasenformat fehlen Taktschläge.")
    bits = activity >= threshold
    distances = (bits[..., None, :] != WORDS).sum(axis=-1)
    order = np.argsort(distances, axis=-1)
    first, second = order[..., 0], order[..., 1]
    best = np.take_along_axis(distances, first[..., None], axis=-1)[..., 0]
    runner_up = np.take_along_axis(distances, second[..., None], axis=-1)[..., 0]
    enough = bits.sum(axis=-1) >= (3 if exact else 2)
    valid = enough & (first < len(CODES) - 1) & (best <= (0 if exact else 1)) & (best < runner_up)
    return np.where(valid, first, -1)


def confirm(selected, support, *, threshold=CONFIRM_THRESHOLD):
    """Keep proposals with evidence for at least two of their intended contacts."""
    expected_contacts = WORDS[selected.clip(min=0)].astype(bool)
    two_confirmed = (expected_contacts & (support >= threshold)).sum(axis=-1) >= 2
    return np.where((selected >= 0) & two_confirmed, selected, -1)
