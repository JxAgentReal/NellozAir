"""Use dense contact scores to decide among four-beat phrases or silence."""

from itertools import product

import numpy as np

from . import pocket_code


SYMBOLS = ("rest", "index", "middle")
STEP_MS = 15.625
TRACE_RADIUS = 12
WINDOW_RADIUS = 6
MIN_SYMBOL_SUPPORT = .20
GATE_SCORES = (.90, .95, .98, .99, .995)
CLOCKED_TRIAL_THRESHOLD = .95
CLOCKED_CODES = tuple((a, b, (a + b) % 3, (a + 2 * b) % 3)
                      for a, b in product(range(3), repeat=2) if a or b)


def phrase_entries(language):
    if language not in ("de", "en"):
        raise ValueError("Wähle Deutsch oder Englisch.")
    longest = sorted(pocket_code.SPRINT[language], key=lambda phrase: -len(pocket_code.words(phrase)))
    return [{"text": phrase, "pattern": f"phrase-{language}-{i}", "cues": tuple(SYMBOLS[mark] for mark in code)}
            for i, (phrase, code) in enumerate(zip(longest, CLOCKED_CODES[:-2]))]


def beat_likelihoods(contact_scores):
    """Pool two finger scores over each beat and provide a silence score."""
    activity = np.max(contact_scores[..., :2], axis=-2)
    silence = 1 - np.max(activity, axis=-1, keepdims=True)
    weights = np.maximum(.001, np.concatenate((silence, activity), axis=-1))
    return weights / weights.sum(axis=-1, keepdims=True)


FOREIGN_THRESHOLD = .60
FOREIGN_MARGIN = .15


def foreign_evidence(probabilities):
    """Keep clear foreign activations distinct from intentional silence."""
    intended = probabilities[..., 1:3].max(axis=-1)
    foreign = probabilities[..., 3:].sum(axis=-1)
    return np.where((foreign >= FOREIGN_THRESHOLD) & (foreign >= intended + FOREIGN_MARGIN), foreign, 0)


def contact_evidence(probabilities, foreign=None):
    target = probabilities[..., 1:3]
    if foreign is None and probabilities.shape[-1] > 3:
        foreign = foreign_evidence(probabilities)
    return target if foreign is None else np.concatenate((target, foreign[..., None]), axis=-1)


def foreign_beats(contact_scores):
    if contact_scores.shape[-1] == 2:
        return np.zeros(contact_scores.shape[:-2], dtype=bool)
    return contact_scores[..., 2].max(axis=-1) >= FOREIGN_THRESHOLD


def veto_contact(foreign, center):
    return foreign[max(0, center - 2):center + 3].max(initial=0) >= FOREIGN_THRESHOLD


def smooth_contact(scores):
    return (scores[..., :-2, :] + scores[..., 1:-1, :] + scores[..., 2:, :]) / 3


def rank_phrases(likelihoods):
    """Rank the eight patterns and explicit silence, with an absolute support check."""
    codes = np.array((*CLOCKED_CODES, (0, 0, 0, 0)))
    per_symbol = likelihoods[..., np.arange(4)[None, :], codes]
    weights = np.prod(per_symbol, axis=-1)
    strongest = weights.argmax(axis=-1)
    chosen_weight = np.take_along_axis(weights, strongest[..., None], axis=-1)[..., 0]
    support = np.take_along_axis(per_symbol.min(axis=-1), strongest[..., None], axis=-1)[..., 0]
    relative_score = chosen_weight / weights.sum(axis=-1)
    return strongest, relative_score, support


def select_phrases(ranked, threshold, blocked=False):
    best, scores, support = ranked
    valid = (best < len(CLOCKED_CODES)) & (scores >= threshold) & (support >= MIN_SYMBOL_SUPPORT) & ~np.asarray(blocked)
    return np.where(valid, best, -1)
