"""Verify phrase code distance and replay sampled retail-band slot errors."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from . import pocket_code as code
from .pocket_checked import PAUSE_MS, checked_book
from .pocket_decoder import decode_events


TRIALS = 2400
PACE = (2.5, 3.3)
PAUSE_BUFFER_MS = 140


def edits(sequence):
    for i, bit in enumerate(sequence):
        yield sequence[:i] + sequence[i + 1:]
        yield sequence[:i] + ("0" if bit == "1" else "1") + sequence[i + 1:]
    for i in range(len(sequence) + 1):
        for bit in "01":
            yield sequence[:i] + bit + sequence[i:]


def audit(vocabulary):
    patterns = set(vocabulary.values())
    mutation_count = aliases = 0
    for group in patterns:
        for variant in edits(group):
            mutation_count += 1
            aliases += int(variant in patterns)
    return {"codes": len(patterns), "enumerated_single_edits": mutation_count, "valid_aliases": aliases}


def channels(slots):
    groups = defaultdict(lambda: defaultdict(list))
    for slot in slots:
        groups[(slot["archive"], slot["session"])][slot["expected"]].append(slot["events"])
    return {key: values for key, values in groups.items() if all(values[label] for label in code.LABELS[:2])}


def sequence_events(groups, phrases, timing, curated_slots, random, checked):
    clock = 0.
    result = []
    for phrase in phrases:
        bits = groups[phrase]
        for i, bit in enumerate(bits):
            sampled = random.choice(curated_slots[code.LABELS[int(bit)]])
            for event in sampled:
                result.append({"label": event["label"], "stamp": clock + i * timing + event["delta_ms"]})
        if checked:
            clock += (len(bits) - 1) * timing + PAUSE_MS + PAUSE_BUFFER_MS
        else:
            clock += len(bits) * timing
    return sorted(result, key=lambda event: event["stamp"]), clock


def replay(language, checked, rate, examples):
    vocabulary = checked_book(language) if checked else code.sprint_book(language)
    timing = 1000 / rate
    counters = Counter()
    for phrases, curated, seed in examples:
        expected = " ".join(phrases)
        events, duration = sequence_events(vocabulary, phrases, timing, curated, Random(seed), checked)
        output = decode_events(events, language, True, checked=checked, end_stamp=duration)
        truth, written = code.words(expected), code.words(output)
        counters["expected_words"] += len(truth)
        counters["expected_characters"] += len(" ".join(truth))
        counters["written_words"] += len(written)
        counters["restored_messages"] += int(truth == written)
        counters["empty_messages"] += int(not written)
        counters["wrong_nonempty_messages"] += int(bool(written) and written != truth)
        counters["word_edits"] += code.edit_distance(truth, written)
        counters["ideal_elapsed_ms"] += duration
    return {
        **dict(counters), "trials": len(examples),
        "message_exact_rate": counters["restored_messages"] / len(examples),
        "word_error_rate": counters["word_edits"] / counters["expected_words"],
        "ideal_text_wpm_without_errors": counters["expected_words"] * 60_000 / counters["ideal_elapsed_ms"],
        "ideal_standard_wpm_without_errors": counters["expected_characters"] * 12_000 / counters["ideal_elapsed_ms"],
    }


def evaluate(capture_data):
    profile = channels(capture_data["meta_direct_slots"])
    if not profile:
        raise ValueError("Keine archivierten Kontaktfehler für beide Sprint-Finger gefunden.")
    languages = {}
    for language, catalog in code.SPRINT.items():
        random = Random(37831)
        candidates = tuple(profile.values())
        examples = [(random.sample(catalog, 5), random.choice(candidates), random.getrandbits(64))
                    for _ in range(TRIALS)]
        languages[language] = {
            "checked_single_edit_audit": audit(checked_book(language)),
            "pace": {str(rate): {"prefix": replay(language, False, rate, examples),
                                 "checked": replay(language, True, rate, examples)}
                     for rate in PACE},
        }
    return {
        "protocol": "Replay simulation. Contacts drawn from one historical session per simulated message. "
                    "Unlabelled idle time, motor variation, human retries and real text entry are not measured.",
        "source_slots": len(capture_data["meta_direct_slots"]), "historical_sessions": len(profile),
        "assumed_boundary_pause_ms": PAUSE_MS + PAUSE_BUFFER_MS,
        "languages": languages,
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
