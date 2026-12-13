"""Spelling with timed thumb–index contacts and explicit rejection."""

from collections import Counter
from functools import lru_cache

import numpy as np

from . import pocket_code as code, pocket_one_finger
from .pocket_decoder import decode_table


BEATS = 8
END = "<end>"
SHIFT = "<shift>"


def tap_difficulty(marks):
    return sum(a and b for a, b in zip(marks, marks[1:])), marks


# The 14 nonconstant affine binary functions of three inputs each have
# weight four and differ in at least four positions from any other row.
CODES = tuple(sorted(
    (tuple(((mask & i).bit_count() & 1) ^ parity for i in range(BEATS))
     for mask in range(1, BEATS) for parity in (0, 1)),
    key=tap_difficulty,
))


def decode_blocks(activity, *, marks=CODES, threshold=pocket_one_finger.DEFAULT_THRESHOLD):
    """Return one symbol per block. A malformed block produces an erasure."""
    activity = np.asarray(activity)
    width = len(marks[0])
    if activity.shape[-1] != width:
        raise ValueError("Für dieses Buchstabierformat fehlen Taktschläge.")
    rows = np.asarray((*marks, (0,) * width, (1,) * width))
    distances = ((activity[..., None, :] >= threshold) != rows).sum(axis=-1)
    first = distances.argmin(axis=-1)
    return np.where((first < len(marks)) & (distances.min(axis=-1) <= 1), first, -1)


@lru_cache(maxsize=4)
def alphabet(language, size=len(CODES)):
    train, _ = code.corpus(language)
    weights = Counter(char for line in train for word in line for char in word)
    weights = {char: max(1, weights[char]) for char in code.LETTERS}
    weights.update({END: sum(len(line) for line in train), SHIFT: 50})
    # Assign easy patterns first for symbols with the largest use within each branch.
    symbols = "0123456789abcd"[:size]
    original = code.prefix_codes(weights, symbols)
    branches = {}
    for label, sequence in original.items():
        for i, mark in enumerate(sequence):
            branches.setdefault(sequence[:i], Counter())[mark] += weights[label]
    ranks = {prefix: {mark: symbols[i] for i, (mark, _) in enumerate(counts.most_common())}
             for prefix, counts in branches.items()}
    return {label: "".join(ranks[sequence[:i]][mark] for i, mark in enumerate(sequence))
            for label, sequence in original.items()}


def word_plan(word, language, marks=CODES):
    if not word or any(char.lower() not in code.LETTERS for char in word):
        raise ValueError("Wähle ein Wort aus unterstützten Buchstaben, Ziffern und Satzzeichen.")
    letters = alphabet(language, len(marks))
    parts = [(char, (letters[SHIFT] if char.isupper() else "") + letters[char.lower()]) for char in word]
    return [(label, tuple(int(mark, 16) for mark in sequence)) for label, sequence in (*parts, (END, letters[END]))]


def read_word(blocks, language, marks=CODES):
    """Return a complete word only if all symbols, including its end, were read."""
    chars, prefixes = decode_table(alphabet(language, len(marks)))
    output = []
    prefix = ""
    shifted = ended = False
    for symbol in blocks:
        if ended or not 0 <= symbol < len(marks):
            return None
        prefix += format(symbol, "x")
        if prefix in prefixes:
            continue
        label = chars.get(prefix)
        if label == END:
            ended = bool(output) and not shifted
            if not ended:
                return None
        elif label == SHIFT and not shifted:
            shifted = True
        elif label is not None and label in code.LETTERS:
            output.append(("ẞ" if label == "ß" else label.upper()) if shifted else label)
            shifted = False
        else:
            return None
        prefix = ""
    return "".join(output) if ended else None
