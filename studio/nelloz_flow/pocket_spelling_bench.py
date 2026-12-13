"""Replay held-out words with measured contacts and continuous unrelated movements."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from . import pocket_code as code, pocket_one_finger as single, pocket_rhythm as rhythm, pocket_spelling as spelling
from .pocket_clock_phase_bench import read_span, trace
from .pocket_clocked import STEP_MS, smooth_contact
from .pocket_event_signal import DELAY, EventWeights
from .pocket_index_fusion_bench import FILES, INTERVAL
from .pocket_one_finger_bench import extract, sample_beats
from .pocket_wrist_bench import SECTIONS, from_event_weights, wrist_recordings


FORMATS = {"seven": single.CODES, "eight": spelling.CODES}
TRIALS = 1000
RADIUS = round(INTERVAL * .35 / STEP_MS)
QUIET_OFFSETS = (-480, -210)


def clips(stamps, scores, span_start):
    active = stamps + rhythm.TARGET_TAP_OFFSET_MS
    rests = stamps[0] + np.array(QUIET_OFFSETS)
    def frames(stamps):
        centers = np.rint((stamps - span_start) / STEP_MS).astype(int) + DELAY
        indices = centers[:, None] + np.arange(-12, 13)
        return smooth_contact(scores[indices])

    return frames(active), frames(rests)


def accepted(activity, support, marks):
    paths = spelling.decode_blocks(activity, marks=marks)
    patterns = np.asarray(marks, dtype=bool)[paths.clip(min=0)]
    required = sum(marks[0]) - 1
    confirmed = (patterns & (support >= single.CONFIRM_THRESHOLD)).sum(axis=-1) >= required
    return {"personal": paths, "confirmed": np.where(confirmed, paths, -1)}


def text_samples(language):
    training, test = code.corpus(language)
    known = {word for line in training for word in line}
    tokens = [word for line in test for word in line]
    unseen = sorted(set(tokens) - known)
    random = np.random.default_rng(8151)
    return {
        "heldout_text": tuple(random.choice(tokens, size=TRIALS)),
        "unseen_word_types": tuple(random.choice(unseen, size=min(TRIALS, len(unseen)), replace=False)),
    }


def gather(symbols, planned):
    boundaries = np.cumsum([len(path) for path in planned[:-1]])
    return np.split(symbols, boundaries)


def word_experiment(words, language, marks, recordings):
    planned = [tuple(symbol for _, symbols in spelling.word_plan(word, language, marks) for symbol in symbols)
               for word in words]
    expected = np.concatenate(planned).astype(int)
    intended = np.asarray(marks)[expected]
    results = {}
    observations = [sample_beats(*clips, intended, np.random.default_rng(5441), RADIUS, 45)
                    for clips in recordings]
    beats = intended.size
    for mode, proposals in accepted(*observations, marks).items():
        written = [spelling.read_word(symbols, language, marks) for symbols in gather(proposals, planned)]
        right = sum(wanted == actual for wanted, actual in zip(words, written, strict=True))
        missing = written.count(None)
        results[mode] = {
            "correct_blocks": int((proposals == expected).sum()), "erased_blocks": int((proposals < 0).sum()),
            "wrong_blocks": int(((proposals >= 0) & (proposals != expected)).sum()),
            "correct_words": right, "wrong_words": len(words) - missing - right, "rejected_words": missing,
            "simulated_correct_text_wpm": right * 60000 / (beats * INTERVAL),
        }
    return {"words": len(words), "blocks": len(expected), "beats": beats,
            "error_free_word_rate": len(words) * 60000 / (beats * INTERVAL), "scores": results}


def phrase_experiment(row, models, recordings):
    targets = np.random.default_rng(1408).integers(len(single.CODES) - 1, size=4800)
    expected = np.asarray(single.CODES)[targets]
    legacy = [extract(row, model, phase_override=rhythm.TARGET_TAP_OFFSET_MS)[2:] for model in models.values()]
    variants = {"two_disjoint_lead_windows": [(old[0], new[1]) for old, new in zip(legacy, recordings, strict=True)],
                "legacy_overlapping_lead_window": legacy}
    result = {}
    for variant, clips in variants.items():
        activity, support = (sample_beats(*item, expected, np.random.default_rng(6061), RADIUS, 45) for item in clips)
        proposed = single.decode(activity)
        result[variant] = {name: {
            "correct": int((selected == targets).sum()),
            "wrong": int(((selected >= 0) & (selected != targets)).sum()),
            "rejected": int((selected < 0).sum()),
        } for name, selected in {"personal": proposed, "confirmed": single.confirm(proposed, support)}.items()}
    return result


def onset_calibration(stamps, scores, span_start):
    """Reserve the last four contacts to measure generalization within a recording."""
    def evidence(times, offset_ms):
        windows = rhythm.contact_windows(times, scores, span_start, offset_ms=offset_ms)
        return windows[..., 0].max(axis=1)

    midpoint = rhythm.TARGET_TAP_OFFSET_MS
    rest = evidence(stamps[0] + np.array(QUIET_OFFSETS), 0)
    floor = float(rest.max())
    fixed_contacts = int((evidence(stamps[4:], midpoint) >= single.DEFAULT_THRESHOLD).sum())
    options = []
    for offset in rhythm.PILOT_OFFSETS_MS:
        contact = evidence(stamps[:3], offset)
        median = float(np.median(contact))
        separation = median - floor
        if median >= .50 and separation >= .08:
            threshold = max(.45, (median + floor) / 2)
            options.append((int((contact >= threshold).sum()), separation, -abs(midpoint - offset), offset, threshold))
    result = {"calibration_contacts": 3, "test_contacts": 4, "lead_in_peak": floor, "fixed_detected": fixed_contacts}
    if not options:
        return {**result, "calibration": None}
    train_hits, separation, _, offset, threshold = max(options)
    detected = int((evidence(stamps[4:], offset) >= threshold).sum())
    return {**result, "calibration": {"offset_ms": offset, "threshold": threshold, "separation": separation,
                                      "calibration_detected": train_hits, "test_detected": detected}}


def retail(root):
    models = {name: EventWeights(root / path) for name, path in FILES.items()}
    calibration = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    fit_ids = {row["id"] for row in calibration["calibration"]}
    selected_ids = {row["id"] for row in calibration["validation"][calibration["selected"]].values()}
    database = (root / "pocket.sqlite3").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE pattern='index' AND posture='frei' AND raw IS NOT NULL AND report IS NOT NULL "
                          "ORDER BY start_ms,id").fetchall()
    words = {language: text_samples(language) for language in ("de", "en")}
    reports = []
    for row in rows:
        if row[0] in fit_ids:
            continue
        _, interval, start, raw = row
        span = read_span(start, raw)
        stamps = start + np.arange(8) * interval
        traces = {name: trace(span, start, model, warmup_ms=rhythm.LEAD_MS)[0] for name, model in models.items()}
        recordings = [clips(stamps, scores, span.start_ms) for scores in traces.values()]
        scores = {name: {language: {group: word_experiment(items, language, marks, recordings)
                                    for group, items in by_group.items()}
                         for language, by_group in words.items()}
                  for name, marks in FORMATS.items()}
        calibration = {name: onset_calibration(stamps, scores, span.start_ms) for name, scores in traces.items()}
        reports.append({"id": row[0], "role": "model_selection" if row[0] in selected_ids else "later_round",
                        "rest_window_offsets_ms": QUIET_OFFSETS, "word_outputs": scores,
                        "early_contact_calibration": calibration,
                        "phrase_sampling_sensitivity": phrase_experiment(row, models, recordings)})
        print("retail", reports[-1]["role"], row[0], flush=True)
    return reports


def continuous_motion(root, source):
    people = json.loads((source / "fetch-summary.json").read_text(encoding="utf-8"))["completed"]
    models = {name: from_event_weights(root / path) for name, path in FILES.items()}
    summary = {}
    for channel_map in (0, 1):
        aggregate = defaultdict(lambda: {"blocks": 0, "personal": 0, "confirmed": 0})
        for person in people:
            for label, (_, recording) in wrist_recordings(source / person, models, channel_map).items():
                group = "neutral" if label == SECTIONS[0] else "motion"
                for name, marks in FORMATS.items():
                    beats = len(marks[0])
                    for phase in np.arange(4) * INTERVAL / 4:
                        first = 1000 + phase
                        duration = len(recording["primary"].scores) * STEP_MS
                        count = int((duration - first) // (INTERVAL * beats))
                        if count <= 0:
                            continue
                        stamps = first + np.arange(count * beats) * INTERVAL
                        observations = [rhythm.contact_windows(stamps, item.scores, 0)[..., 0].max(axis=1).reshape(-1, beats)
                                        for item in recording.values()]
                        totals = aggregate[(group, name, float(phase))]
                        totals["blocks"] += count
                        for mode, decisions in accepted(*observations, marks).items():
                            totals[mode] += int((decisions >= 0).sum())
        summary[str(channel_map)] = {group: {name: {str(phase): counts for (g, n, phase), counts in aggregate.items()
                                                   if (g, n) == (group, name)} for name in FORMATS}
                                     for group in ("motion", "neutral")}
    return {"people": people, "eight_channel_subsets": summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wrist-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        result = {
            "protocol": "Words are drawn from the existing fixed Tatoeba test split; unseen types are absent from "
                        "its training split. No target word is available to the decoder. Retail replay recombines "
                        "windows from eight individual index-finger contacts and two nonoverlapping lead-in bands "
                        "within each round; up to 45 ms artificial jitter. These correlated simulations estimate "
                        "sensitivity, not recognition or typing rates in an uninterrupted trial. Continuous "
                        "motion uses archived lab data, with two eight-channel selections and four clock starts.",
            "interval_ms": INTERVAL, "retail_replay": retail(args.root),
            "continuous_unrelated_motion": continuous_motion(args.root, args.wrist_source),
        }
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
