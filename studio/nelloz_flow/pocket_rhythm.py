"""Play one cue sequence and compare Sprint detectors on the same sEMG span."""

from functools import lru_cache
from random import Random

import numpy as np

from studio_semg import BAND_HZ
from . import pocket_code, pocket_one_finger, signal
from .morse import ContactGate
from .pocket_clocked import (CLOCKED_CODES, CLOCKED_TRIAL_THRESHOLD, STEP_MS, SYMBOLS, WINDOW_RADIUS,
                             beat_likelihoods, contact_evidence, foreign_beats, phrase_entries, rank_phrases,
                             select_phrases, smooth_contact, veto_contact)
from .pocket_event_signal import DELAY, DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP, EventGate, contact_gaps
from .pocket_peak import CONSERVATIVE_THRESHOLD, PeakGate
from .pocket_signal import fit_window


BEAT_INTERVALS = (600, 500, 400, 333, 300)
TRANSITIONS = ("rest", "rest", "index", "rest", "middle", "index", "index", "middle", "middle")
CHECK_TRANSITIONS = ("rest", *reversed(TRANSITIONS[1:]))
PATTERNS = {
    "index": ("index",) * 8,
    "middle": ("middle",) * 8,
    "pairs": ("index", "index", "middle", "middle") * 2,
    "alternating": ("index", "middle") * 4,
    "transitions": TRANSITIONS * 2 + TRANSITIONS[:1],
    "transitions-check": CHECK_TRANSITIONS * 2 + CHECK_TRANSITIONS[:1],
    "clocked": ("index", "middle", "rest", "middle",
                "middle", "rest", "middle", "middle",
                "rest", "index", "index", "middle",
                "index", "index", "middle", "rest"),
    "quiet": (),
}
LEAD_MS = 1050
TAIL_MS = 600
QUIET_MS = 20_000
TARGET_TAP_OFFSET_MS = 100
PILOT_OFFSETS_MS = (-25, 0, 25, 50, 75, 100, 125, 150, 175, 200)
PHRASE_REPETITIONS = 3
TEXT_TRIAL_WORDS = 100
TEXT_INTERVAL_MS = 300
TEXT_MAX_BLOCKS = 23
SHORT_TEXT_WORDS = 50
SHORT_TEXT_MAX_BLOCKS = 12
SHORT_CLOCKED_INTERVAL_MS = 400
SHORT_CLOCKED_TEXT = tuple(f"{pair}phrase-{language}-{SHORT_TEXT_WORDS}"
                          for pair in ("", "ring-") for language in ("de", "en"))
LONG_CLOCKED_TEXT = tuple(f"{pair}phrase-{language}-{TEXT_TRIAL_WORDS}"
                         for pair in ("", "ring-") for language in ("de", "en"))
GUIDED_CLOCKED_TEXT = tuple(f"guided-{pattern}" for pattern in SHORT_CLOCKED_TEXT)
TEXT_PATTERNS = (*SHORT_CLOCKED_TEXT, *LONG_CLOCKED_TEXT, *GUIDED_CLOCKED_TEXT,
                 "one-pilot-phrase-de-50", "one-pilot-phrase-en-50")


def finger_pair(pattern):
    return ("index", "ring") if pattern.removeprefix("guided-").startswith("ring-phrase-") else ("index", "middle")


def is_text_trial(pattern):
    return isinstance(pattern, str) and pattern in TEXT_PATTERNS


def is_one_finger(pattern):
    return isinstance(pattern, str) and pattern.startswith(("one-phrase-", "one-pilot-phrase-"))


def has_one_finger_pilot(pattern):
    return isinstance(pattern, str) and pattern.startswith("one-pilot-phrase-")


def text_language(pattern):
    return pattern.rsplit("-", 2)[-2]


def text_words(pattern):
    return int(pattern.rsplit("-", 1)[-1])


def text_interval(pattern):
    return SHORT_CLOCKED_INTERVAL_MS if pattern in (*SHORT_CLOCKED_TEXT, *GUIDED_CLOCKED_TEXT) else TEXT_INTERVAL_MS


def text_plan(language, ident, target_words, *, single=False):
    """Choose an exact-length prompt whose recorded signal fits in the band buffer."""
    catalog = pocket_one_finger.catalog(language) if single else phrase_entries(language)
    sizes = [len(pocket_code.words(entry["text"])) for entry in catalog]

    @lru_cache(maxsize=None)
    def possible(left, blocks, previous):
        if left <= 0 or blocks <= 0:
            return left == 0
        return any(i != previous and possible(left - size, blocks - 1, i) for i, size in enumerate(sizes))

    rng = Random(ident)
    left = target_words
    remaining = SHORT_TEXT_MAX_BLOCKS if target_words == SHORT_TEXT_WORDS else TEXT_MAX_BLOCKS
    previous = -1
    result = []
    while left:
        candidates = [i for i, size in enumerate(sizes) if i != previous and possible(left - size, remaining - 1, i)]
        if not candidates:
            raise ValueError("Für dieses Sprachmaterial fehlt ein Testtext in der vorgegebenen Länge.")
        picked = rng.choice(candidates)
        result.append(catalog[picked])
        left, remaining, previous = left - sizes[picked], remaining - 1, picked
    return result


def scheduled(pattern, ident):
    if not is_text_trial(pattern):
        cues, phrase = plan(pattern)
        return cues, phrase, None
    single = is_one_finger(pattern)
    blocks = text_plan(text_language(pattern), ident, text_words(pattern), single=single)
    second = finger_pair(pattern)[1]
    cues = tuple(second if cue == "middle" else cue for block in blocks for cue in block["cues"])
    if single:
        cues = pocket_one_finger.PILOT + cues
    return cues, None, blocks


def plan(pattern):
    if isinstance(pattern, str):
        if pattern in PATTERNS:
            return PATTERNS[pattern], None
        pair = finger_pair(pattern)
        logical_pattern = pattern.removeprefix("ring-").removeprefix("one-pilot-").removeprefix("one-")
        prefix, _, suffix = logical_pattern.partition("-")
        language, _, _ = suffix.partition("-")
        if prefix == "phrase" and language in ("de", "en"):
            pilot = has_one_finger_pilot(pattern)
            catalog = pocket_one_finger.catalog(language, pilot=pilot) if is_one_finger(pattern) else phrase_entries(language)
            for entry in catalog:
                if entry["pattern"] == pattern.removeprefix("ring-"):
                    cues = tuple(pair[1] if cue == "middle" else cue for cue in entry["cues"])
                    prefix = pocket_one_finger.PILOT if pilot else ()
                    return prefix + cues * PHRASE_REPETITIONS, entry["text"]
    raise ValueError("Wähle ein verfügbares Rhythmusmuster.")


def text_result(challenge, candidates, language, seconds):
    """Decode the selected codes independently of the prompt, then compare the resulting text."""
    entries = phrase_entries(language)
    expected = [entry["text"] for entry in challenge]
    outputs = [entries[i]["text"] if i is not None and 0 <= i < len(entries) else ""
               for i in (row["selected"] for row in candidates)]
    aligned = list(zip(expected, outputs, strict=True))
    correct_words = sum(len(pocket_code.words(wanted)) for wanted, actual in aligned if wanted == actual)
    written = " ".join(actual for actual in outputs if actual)
    score = pocket_code.text_score(" ".join(expected), written, seconds)
    return {**score, "written": written, "correct_words": correct_words,
            "correct_text_words_per_minute": 60 * correct_words / seconds,
            "correct_phrases": sum(wanted == actual for wanted, actual in aligned),
            "incorrect_phrases": sum(bool(actual) and wanted != actual for wanted, actual in aligned),
            "rejected_phrases": sum(not actual for actual in outputs)}


def metrics(expected, stamps, detected, interval):
    offset = TARGET_TAP_OFFSET_MS
    tolerance = min(210, interval * .44)
    buckets = [[] for _ in stamps]
    unmatched = rejected = 0
    for event in detected:
        if event["label"] == "uncertain":
            rejected += 1
            continue
        closest = min(range(len(stamps)), key=lambda index: abs(event["time_ms"] - stamps[index] - offset))
        if abs(event["time_ms"] - stamps[closest] - offset) <= tolerance:
            buckets[closest].append(event)
        else:
            unmatched += 1
    correct = wrong = missed = repeated = rest_clean = rest_false = 0
    attempts = []
    for wanted, scheduled, found in zip(expected, stamps, buckets, strict=True):
        prediction = min(found, key=lambda event: abs(event["time_ms"] - scheduled - offset)) if found else None
        accepted = prediction["label"] if prediction else None
        if wanted == "rest":
            rest_false += int(bool(found))
            rest_clean += int(not found)
            extras = len(found)
        else:
            correct += int(accepted == wanted)
            wrong += int(accepted is not None and accepted != wanted)
            missed += int(accepted is None)
            extras = max(0, len(found) - 1)
        repeated += extras
        attempts.append({"expected": wanted, "observed": accepted, "extras": extras,
                         "reaction_ms": round(prediction["time_ms"] - scheduled) if prediction else None})
    accepted_count = correct + wrong + repeated + unmatched
    expected_contacts = correct + wrong + missed
    return {"correct": correct, "wrong": wrong, "missed": missed, "extra": repeated + unmatched,
            "rejected": rejected, "precision": correct / accepted_count if accepted_count else None,
            "recall": correct / expected_contacts if expected_contacts else None,
            "rest_clean": rest_clean, "rest_false": rest_false,
            "attempts": attempts}


def contact_windows(stamps, score_trace, start, *, offset_ms=TARGET_TAP_OFFSET_MS):
    centers = np.rint((np.asarray(stamps) + offset_ms - start) / STEP_MS).astype(int) + DELAY
    offsets = np.arange(-WINDOW_RADIUS - 1, WINDOW_RADIUS + 2)
    sample_indexes = centers[:, None] + offsets
    if sample_indexes.min() < 0 or sample_indexes.max() >= len(score_trace):
        raise ValueError("Für dieses Timing fehlen Banddaten am Rand der Aufnahme.")
    return smooth_contact(score_trace[sample_indexes])


def decode_clocked(window):
    weights = beat_likelihoods(window).reshape(-1, 4, len(SYMBOLS))
    ranked = rank_phrases(weights)
    blocked = foreign_beats(window).reshape(-1, 4).any(axis=-1)
    return select_phrases(ranked, CLOCKED_TRIAL_THRESHOLD, blocked), ranked, blocked


def score_clocked(expected, stamps, score_trace, start, fingers=("index", "middle"), *, offset_ms=TARGET_TAP_OFFSET_MS):
    """Score each four-beat block independently of hard events."""
    window = contact_windows(stamps, score_trace, start, offset_ms=offset_ms)
    selected, ranked, blocked = decode_clocked(window)
    marks = ("rest", *fingers)
    desired = np.array([CLOCKED_CODES.index(tuple(marks.index(label) for label in expected[i:i + 4]))
                        for i in range(0, len(expected), 4)])
    known = selected >= 0
    matches = selected == desired
    return {"blocks": len(desired), "correct": int(matches.sum()), "wrong": int((known & ~matches).sum()),
            "rejected": int((~known).sum()), "foreign_blocks": int(blocked.sum()), "threshold": CLOCKED_TRIAL_THRESHOLD,
            "candidates": [{"expected": int(reference), "selected": int(candidate) if candidate >= 0 else None,
                            "relative_score": round(float(relative), 4), "weakest_beat": round(float(weakest), 4)}
                           for reference, candidate, relative, weakest in zip(desired, selected, ranked[1], ranked[2], strict=True)]}


def one_finger_stats(desired, selected, exact):
    matches = selected == desired
    return {"blocks": len(desired), "correct": int(matches.sum()), "wrong": int(((selected >= 0) & ~matches).sum()),
            "rejected": int((selected < 0).sum()),
            "candidates": [{"selected": int(item) if item >= 0 else None} for item in selected],
            "exact": int(((exact == desired) & matches).sum())}


def score_one_finger(expected, stamps, score_trace, start, *, offset=TARGET_TAP_OFFSET_MS,
                     threshold=pocket_one_finger.DEFAULT_THRESHOLD, support_trace=None):
    width = pocket_one_finger.BEATS
    scores = contact_windows(stamps, score_trace, start, offset_ms=offset)[..., 0].max(axis=1).reshape(-1, width)
    desired = np.array([pocket_one_finger.CODES.index(tuple(int(cue == "index") for cue in expected[i:i + width]))
                        for i in range(0, len(expected), width)])
    selected = pocket_one_finger.decode(scores, threshold=threshold)
    exact = pocket_one_finger.decode(scores, exact=True, threshold=threshold)
    result = one_finger_stats(desired, selected, exact)
    if support_trace is not None:
        support = contact_windows(stamps, support_trace, start, offset_ms=offset)[..., 0].max(axis=1).reshape(-1, width)
        result["confirmed"] = one_finger_stats(desired, pocket_one_finger.confirm(selected, support), exact)
    return result


def calibrate_one_finger_pilot(stamps, score_trace, start):
    """Fit contact threshold and timing from the pilot alone."""
    expected = np.asarray(pocket_one_finger.PILOT) == "index"
    choices = []
    for offset in PILOT_OFFSETS_MS:
        scores = contact_windows(stamps, score_trace, start, offset_ms=offset)[..., 0].max(axis=1)
        # A robust separation ignores the weakest contact, while all pauses must stay below threshold.
        contact_floor = float(np.partition(scores[expected], 1)[1])
        pause_ceiling = float(scores[~expected].max())
        separation = contact_floor - pause_ceiling
        threshold = max(.55, (contact_floor + pause_ceiling) / 2)
        hits = int((scores[expected] >= threshold).sum())
        rest = int((scores[~expected] < threshold).sum())
        if hits >= 2 and rest == int((~expected).sum()) and separation >= .08:
            choices.append((hits, separation, -abs(offset - TARGET_TAP_OFFSET_MS), offset, threshold))
    if not choices:
        return None
    hits, separation, _, offset, threshold = max(choices)
    return {"offset_ms": offset, "threshold": threshold, "contacts": hits, "separation": separation}


def phrase_false_activations(score_trace, start, first, duration, *, support_trace=None):
    """Test four alternative clock phases on the same recorded interval."""
    number_of_phrases = len(phrase_entries("de"))
    modes = [
        ("four_slow", SHORT_CLOCKED_INTERVAL_MS, 4),
        ("four_fast", TEXT_INTERVAL_MS, 4),
        ("seven_corrected", TEXT_INTERVAL_MS, pocket_one_finger.BEATS),
        ("seven_exact", TEXT_INTERVAL_MS, pocket_one_finger.BEATS),
    ]
    if support_trace is not None:
        modes.append(("seven_confirmed", TEXT_INTERVAL_MS, pocket_one_finger.BEATS))
    report = {}
    for mode, interval, beats in modes:
        phases = []
        for phase in np.arange(4) * interval / 4:
            count = max(0, int((duration - phase) // (interval * beats)))
            used = []
            if count:
                stamps = first + phase + np.arange(count * beats) * interval
                window = contact_windows(stamps, score_trace, start)
                if beats == 4:
                    selected, _, _ = decode_clocked(window)
                else:
                    activity = window[..., 0].max(axis=1).reshape(-1, beats)
                    selected = pocket_one_finger.decode(activity, exact=mode == "seven_exact")
                    if mode == "seven_confirmed":
                        support = contact_windows(stamps, support_trace, start)[..., 0].max(axis=1).reshape(-1, beats)
                        selected = pocket_one_finger.confirm(selected, support)
                used = [{"block": int(i) + 1, "phrase_id": int(selected[i])}
                        for i in np.flatnonzero((selected >= 0) & (selected < number_of_phrases))]
            phases.append({"offset_ms": float(phase), "blocks": count, "phrases": len(used), "outputs": used})
        report[mode] = {"interval_ms": interval, "beats_per_phrase": beats, "phases": phases,
                        "maximum_phrases": max(row["phrases"] for row in phases)}
    return report


def analyze(span, first_cue, interval, expected, models, *, clocked=False, fingers=("index", "middle"),
            single=False, pilot_count=0, index_support=None):
    sample_rate = BAND_HZ / 1000
    quiet = span.samples[:round((first_cue - span.start_ms - 150) * sample_rate)]
    gates = {}
    for name, model in models.items():
        if name.startswith("direct"):
            gap, same = contact_gaps(name)
            gates[name] = EventGate(quiet, model, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=gap, same_finger_gap=same)
        elif name == "release":
            gates[name] = ContactGate(quiet, fit_window)
        else:
            gates[name] = PeakGate(quiet, CONSERVATIVE_THRESHOLD)
    detected = {name: [] for name in models}
    dense = {name: None for name in models
             if (clocked or single or not expected) and name.startswith("direct")
             and contact_gaps(name) == (LIVE_MINIMUM_GAP, LIVE_MINIMUM_GAP)}
    verifier = EventGate(quiet, index_support, DIRECT_THRESHOLD, DIRECT_MARGIN) if index_support is not None else None
    support_trace = np.zeros((len(span.samples) // signal.HOP, 1), dtype=np.float32) if verifier else None
    onset = 0
    for block_index, left in enumerate(range(0, len(span.samples) - signal.HOP + 1, signal.HOP)):
        if left / sample_rate < first_cue - span.start_ms - 750:
            continue
        block = span.samples[left:left + signal.HOP]
        if verifier:
            support_trace[block_index, 0] = verifier.probabilities(block)[1]
        for name, gate in gates.items():
            active = bool(gate.segment) if name == "release" else False
            if name in dense:
                scores = gate.probabilities(block)
                contact = contact_evidence(scores)
                if dense[name] is None:
                    dense[name] = np.zeros((len(span.samples) // signal.HOP, len(contact)), dtype=np.float32)
                dense[name][block_index] = contact
                proposal = gate.filter.push(scores)
            else:
                proposal = gate.push(block)
            if name == "release" and not active and gate.segment:
                onset = left / sample_rate
            if proposal is None:
                continue
            if name.startswith("direct"):
                result = proposal
                relative = (block_index - gate.filter.index + result["position"]) * signal.HOP / sample_rate
            elif name != "release":
                index, windows = proposal
                relative = (block_index - gate.i + index) * signal.HOP / sample_rate
                result = models[name].classify_windows(windows)
            else:
                relative = onset
                result = models[name].classify(proposal)
            if result["label"] != "rest":
                actual = fingers[1] if result["label"] == "middle" else result["label"]
                detected[name].append({**result, "label": actual, "time_ms": span.start_ms + relative})
    if not expected:
        results = {}
        for name, found in detected.items():
            observed = [event for event in found if first_cue <= event["time_ms"] < first_cue + QUIET_MS]
            mistakes = sum(event["label"] != "uncertain" for event in observed)
            results[name] = {"extra": mistakes, "rejected": len(observed) - mistakes,
                             "extra_per_minute": mistakes * 60000 / QUIET_MS, "events": observed}
            trace = dense.get(name)
            if trace is not None:
                results[name]["phrase_false_activations"] = phrase_false_activations(
                    trace, span.start_ms, first_cue, QUIET_MS,
                    support_trace=support_trace if name == "direct_meta_personal" else None)
        return results
    stamps = [first_cue + i * interval for i in range(len(expected))]
    for pair_name, guard_name, hybrid_name in (("direct_ring", "direct_ring_foreign", "direct_ring_joint"),
                                               ("direct_ring_fit", "direct_ring_foreign_fit", "direct_ring_joint_fit")):
        if pair_name not in dense or guard_name not in dense:
            continue
        preferred, guard = dense[pair_name], dense[guard_name]
        if preferred is None or guard is None:
            continue
        evidence = guard[:, -1]
        dense[hybrid_name] = np.column_stack((preferred, evidence))
        detected[hybrid_name] = [event for event in detected[pair_name]
                                 if not veto_contact(evidence, round((event["time_ms"] - span.start_ms) / STEP_MS) + DELAY)]
    results = {name: {**metrics(expected, stamps, events, interval), "events": events} for name, events in detected.items()}
    for name, trace in dense.items():
        if trace is not None:
            if single:
                phrase = expected[pilot_count:]
                scheduled = stamps[pilot_count:]
                support = support_trace if name == "direct_meta_personal" else None
                results[name]["one_finger"] = score_one_finger(phrase, scheduled, trace, span.start_ms, support_trace=support)
                if pilot_count:
                    calibration = calibrate_one_finger_pilot(stamps[:pilot_count], trace, span.start_ms)
                    results[name]["one_finger_pilot"] = None if calibration is None else {
                        **calibration, **score_one_finger(phrase, scheduled, trace, span.start_ms,
                                                         offset=calibration["offset_ms"], threshold=calibration["threshold"],
                                                         support_trace=support)}
            else:
                results[name]["clocked"] = score_clocked(expected, stamps, trace, span.start_ms, fingers)
    return results
