"""Compute held-out contact cost for explicitly confirmed word suggestions."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

from . import pocket_code as code


START = "<start>"
LIMIT = 4
LARGE_PREFIX = 12


class NextWord:
    def __init__(self, sentences):
        counts = Counter()
        follows = defaultdict(Counter)
        pairs = defaultdict(Counter)
        chars = Counter()
        for line in sentences:
            previous, recent = START, START
            for word in line:
                follows[recent][word] += 1
                pairs[(previous, recent)][word] += 1
                counts[word] += 1
                chars.update(word)
                previous, recent = recent, word
        self.follows = {key: counts.most_common(LARGE_PREFIX) for key, counts in follows.items()}
        self.pairs = {key: counts.most_common(LARGE_PREFIX) for key, counts in pairs.items()
                      if sum(counts.values()) >= 8}
        by_prefix = defaultdict(list)
        for word, frequency in counts.most_common():
            for n in range(1, len(word)):
                prefix = word[:n]
                if len(by_prefix[prefix]) < LIMIT:
                    by_prefix[prefix].append(word)
        self.common = {key: tuple(value) for key, value in by_prefix.items()}
        self.common[""] = tuple(word for word, frequency in counts.most_common(LIMIT))
        total = sum(counts.values())
        self.weights = {char: max(12, chars[char]) for char in code.LETTERS}
        self.weights["<end>"] = total
        self.weights["<choose>"] = total

    @lru_cache(maxsize=16384)
    def candidates(self, previous, recent, prefix):
        ranks = Counter()
        for probability, values in ((4, self.pairs.get((previous, recent), ())), (1, self.follows.get(recent, ()))):
            for rank, (word, count) in enumerate(values):
                if word.startswith(prefix):
                    ranks[word] += probability * (LARGE_PREFIX - rank)
        for rank, word in enumerate(self.common.get(prefix, ())):
            ranks[word] += LIMIT - rank
        return tuple(sorted(ranks, key=lambda word: (-ranks[word], word))[:LIMIT])


def contact_cost(word, before, predictor, alphabet, chars):
    # First gesture chooses a prediction or opens the spelling sequence.
    # In binary mode 0 enters prediction selection and 1 enters spelling.
    suggestion_prices = (1, 1, 1) if len(alphabet) == 4 else (2, 3, 4, 4)
    head = predictor.candidates(*before, "")[:len(suggestion_prices)]
    spelling = 0
    cost = 1 + len(chars["<end>"]) + sum(len(chars[char]) for char in word)
    chosen_prefix = len(word)
    for size in range(len(word)):
        if size == 0:
            candidates = head
            if word in candidates and suggestion_prices[candidates.index(word)] < cost:
                cost = suggestion_prices[candidates.index(word)]
                chosen_prefix = 0
        else:
            candidates = predictor.candidates(*before, word[:size])
            if word in candidates:
                choose = len(chars["<choose>"]) + (1 if len(alphabet) == 4 else 2)
                option = 1 + spelling + choose
                if option < cost:
                    cost = option
                    chosen_prefix = size
        spelling += len(chars[word[size]])
    return cost, chosen_prefix


def evaluate(language):
    train, test = code.corpus(language)
    predictor = NextWord(train)
    variants = {}
    for alphabet in (code.MARKS[:2], code.MARKS):
        letters = code.prefix_codes(predictor.weights, alphabet)
        contacts = words_count = characters = complete_words = no_spelling = 0
        for line in test:
            previous, recent = START, START
            characters += len(" ".join(line))
            for word in line:
                cost, letters_entered = contact_cost(word, (previous, recent), predictor, alphabet, letters)
                contacts += cost
                words_count += 1
                complete_words += letters_entered == len(word)
                no_spelling += letters_entered == 0
                previous, recent = recent, word
        variants[str(len(alphabet))] = {
            "contacts": contacts, "words": words_count, "characters": characters,
            "contacts_per_text_word": contacts / words_count,
            "contacts_per_second_for_100_text_words_per_minute": contacts * 100 / words_count / 60,
            "contacts_per_second_for_standard_100_wpm": contacts * 500 / characters / 60,
            "whole_words_spelled": complete_words, "words_chosen_without_spelling": no_spelling,
        }
    return {"training_sentences": len(train), "heldout_sentences": len(test),
            "scope": "Contact lower bound for intentional selection on normalized corpus. Omits reading, hesitation and errors.",
            "variants": variants}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {language: evaluate(language) for language in ("de", "en")}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
