"""Replay held-out contact errors in clocked phrase codes with error correction."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import json
import math
from pathlib import Path
from random import Random

from . import pocket_code as code
from .pocket_clocked import CLOCKED_CODES, phrase_entries


PACE = (2.5, 3.3, 4.)
TRIALS = 4800
LABELS = ("rest", "index", "middle")
ERASURE = None


@dataclass(frozen=True)
class Protocol:
    codes: tuple
    distance: int
    binary: bool


def hamming_words():
    words = []
    for a, b, c, d in product((1, 2), repeat=4):
        x, y, z, w = a - 1, b - 1, c - 1, d - 1
        words.append((1 + (x ^ y ^ w), 1 + (x ^ z ^ w), a, 1 + (y ^ z ^ w), b, c, d))
    return tuple(words)


def protocols():
    hamming = hamming_words()
    extended = tuple(word + (1 + sum(bit - 1 for bit in word) % 2,) for word in hamming)
    return {"7_beats_two_fingers": Protocol(hamming, 3, True),
            "8_beats_two_fingers": Protocol(extended, 4, True),
            "4_beats_with_rest": Protocol(CLOCKED_CODES, 3, False)}


def distance_audit(protocol):
    observed = min(sum(a != b for a, b in zip(left, right, strict=True))
                   for left, right in combinations(protocol.codes, 2))
    if observed != protocol.distance or len(set(protocol.codes)) != len(protocol.codes):
        raise ValueError("Der getestete Code hat einen unerwarteten Mindestabstand.")
    return observed


def judge(observed, protocol, *, exact=False):
    if sum(mark in (1, 2) for mark in observed) < 2:
        return None
    unknown = observed.count(ERASURE)
    budget = 1 if exact else protocol.distance
    contenders = []
    for i, wanted in enumerate(protocol.codes):
        differences = sum(a != b for a, b in zip(observed, wanted, strict=True) if a is not ERASURE)
        if 2 * differences + unknown < budget:
            contenders.append(i)
    return contenders[0] if len(contenders) == 1 else None


def channels(slots):
    groups = defaultdict(lambda: defaultdict(list))
    for slot in slots:
        groups[(slot["archive"], slot["session"])][slot["expected"]].append(slot["events"])
    return tuple(group for group in groups.values() if all(group[label] for label in LABELS))


def render(codeword, session, random, step_ms, binary):
    heard = [set() for _ in codeword]
    take_window = min(150, step_ms * .48)
    for i, intended in enumerate(codeword):
        for event in random.choice(session[LABELS[intended]]):
            position = i + event["delta_ms"] / step_ms
            nearest = math.floor(position + .5)
            if 0 <= nearest < len(codeword) and abs(position - nearest) * step_ms <= take_window:
                heard[nearest].add(LABELS.index(event["label"]))
    observed = []
    for incoming in heard:
        if len(incoming) == 1:
            observed.append(next(iter(incoming)))
        elif not incoming and not binary:
            observed.append(0)
        else:
            observed.append(ERASURE)
    return observed


def replay(language, protocol, rate, source):
    random = Random(2471)
    phrases = ([entry["text"] for entry in phrase_entries(language)] if not protocol.binary else
               sorted(code.SPRINT[language], key=lambda phrase: -len(code.words(phrase)))[:len(protocol.codes) - 2])
    selected = protocol.codes[:len(phrases)]
    outcomes = {"correcting": Counter(), "exact": Counter()}
    intended_words = 0
    step = 1000 / rate
    for _ in range(TRIALS):
        session = random.choice(source)
        actual = random.randrange(len(phrases))
        target = len(code.words(phrases[actual]))
        intended_words += target
        observed = render(selected[actual], session, random, step, protocol.binary)
        idle = render((0,) * len(selected[actual]), session, random, step, protocol.binary)
        for policy, counts in outcomes.items():
            exact = policy == "exact"
            detected = judge(observed, protocol, exact=exact)
            if detected == actual:
                counts["correct"] += 1
                counts["correct_words"] += target
            elif detected is None:
                counts["rejected"] += 1
            else:
                counts["wrong_valid_code"] += 1
            counts["idle_outputs"] += int(judge(idle, protocol, exact=exact) is not None)
    duration = TRIALS * len(selected[0]) / rate
    for policy, counts in outcomes.items():
        emitted = counts["correct"] + counts["wrong_valid_code"]
        outcomes[policy] = {"correct_fraction": counts["correct"] / TRIALS,
                            "wrong_valid_fraction": counts["wrong_valid_code"] / TRIALS,
                            "precision": counts["correct"] / emitted if emitted else None,
                            "counts": dict(counts),
                            "simulated_correct_text_wpm": counts["correct_words"] * 60 / duration}
    return {"trials": TRIALS, "phrase_count_excluding_two_commands": len(phrases), "seconds_per_phrase": duration / TRIALS,
            "minimum_distance": distance_audit(protocol), "ideal_text_wpm": intended_words * 60 / duration,
            "outcomes": outcomes}


def evaluate(capture_data):
    model_data = capture_data["timing"]["slots_219ms"]
    sources = {name: channels(slots) for name, slots in model_data.items()}
    if any(not source for source in sources.values()):
        raise ValueError("Für dieses Replay fehlen Ruhe- und Kontaktfenster aus derselben historischen Runde.")
    return {
        "protocol": "Conditional re-sampling from one historical session per simulated phrase. "
                    "Reference onsets define the metronome. Beat jitter is from model output only. "
                    "No actual clocked practice, reaction times, retries, or sustained idle behaviour are measured.",
        "recorded_input_slots": {name: len(data) for name, data in model_data.items()},
        "source_sessions": {name: len(data) for name, data in sources.items()},
        "languages": {language: {name: {rule: {str(rate): replay(language, protocol, rate, session)
                                              for rate in PACE} for rule, protocol in protocols().items()}
                                 for name, session in sources.items()} for language in ("de", "en")}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    measured = json.loads(args.slots.read_text(encoding="utf-8"))
    result = evaluate(measured)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
