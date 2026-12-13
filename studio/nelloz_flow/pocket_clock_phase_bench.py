"""Diagnose timing separately from the cue labels in a real four-beat text trial."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median

import numpy as np

from . import pocket_rhythm as rhythm, signal
from .pocket_clocked import STEP_MS, SYMBOLS, contact_evidence
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, FAST_MINIMUM_GAP, EventGate, EventWeights


OFFSETS_MS = (-75, -50, -25, 0, 25, 50, 75, 100, 125, 150, 175, 200, 225)


def trace(span, first_cue, model, *, warmup_ms=750):
    samples_per_ms = signal.BAND_HZ / 1000
    quiet = span.samples[:round((first_cue - span.start_ms - 150) * samples_per_ms)]
    gate = EventGate(quiet, model, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=FAST_MINIMUM_GAP)
    warmup = (first_cue - span.start_ms - warmup_ms) * samples_per_ms
    samples = span.samples[:len(span.samples) // signal.HOP * signal.HOP]
    blocks = samples.reshape(-1, signal.HOP, 8)
    rows = np.zeros((len(blocks), 2), dtype=np.float32)
    events = []
    for i, block in enumerate(blocks):
        if i * signal.HOP < warmup:
            continue
        scores = gate.probabilities(block)
        detected_contact = contact_evidence(scores)[:2]
        rows[i, :len(detected_contact)] = detected_contact
        event = gate.filter.push(scores)
        if event is not None:
            origin = i - gate.filter.index
            events.append({**event, "time_ms": span.start_ms + (origin + event["position"]) * STEP_MS})
    return rows, events


def read_span(start, raw):
    return signal.Span(start - rhythm.LEAD_MS, np.frombuffer(raw, dtype="<u2").reshape(-1, 8))


def independent_offsets(singles, model):
    result = {}
    for label, interval, start, raw in singles:
        _, events = trace(read_span(start, raw), start, model)
        expected = rhythm.PATTERNS[label]
        stamps = [start + interval * i for i in range(len(expected))]
        score = rhythm.metrics(expected, stamps, events, interval)
        result[label] = [row["reaction_ms"] for row in score["attempts"] if row["observed"] == label]
    return result


def scan_trial(row, model, offsets):
    ident, pattern, posture, interval, start, raw = row
    expected, _, blocks = rhythm.scheduled(pattern, ident)
    stamps = [start + interval * i for i in range(len(expected))]
    span = read_span(start, raw)
    rows, _ = trace(span, start, model)
    evaluations = {}
    for offset in offsets:
        trial = rhythm.score_clocked(expected, stamps, rows, span.start_ms, offset_ms=offset)
        language = pattern.removeprefix("ring-").split("-")[1]
        result = rhythm.text_result(blocks, trial["candidates"], language, len(expected) * interval / 1000)
        evaluations[str(offset)] = {key: result[key] for key in ("correct_phrases", "incorrect_phrases",
                                                                "rejected_phrases", "correct_text_words_per_minute")}
        decisions = rhythm.contact_windows(stamps, rows, span.start_ms, offset_ms=offset)
        labels = decisions[..., :2].max(axis=1)
        activity = labels.max(axis=1)
        predictions = labels.argmax(axis=1) + 1
        categories = Counter()
        for cue, predicted, confidence in zip(expected, predictions, activity, strict=True):
            if cue == "rest":
                categories["pause_with_strong_activity" if confidence >= .66 else "pause_clean"] += 1
            elif confidence < .66:
                categories["weak_target_beat"] += 1
            else:
                categories["matching_strong_finger" if cue == SYMBOLS[predicted] else "different_strong_finger"] += 1
        evaluations[str(offset)].update(categories)
    return {"id": ident, "posture": posture, "interval_ms": interval, "blocks": len(blocks), "offsets_ms": evaluations}


def evaluate(root):
    calibration = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    held = {row["id"] for row in calibration["validation"][calibration["selected"]].values()}
    with closing(sqlite3.connect((root / "pocket.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        singles = db.execute("SELECT id,pattern,interval,start_ms,raw FROM rhythm_trials "
                             "WHERE pattern IN ('index','middle') AND raw IS NOT NULL").fetchall()
        trial = db.execute("SELECT id,pattern,posture,interval,start_ms,raw FROM rhythm_trials "
                           "WHERE pattern IN ('phrase-de-100','phrase-en-100') AND raw IS NOT NULL "
                           "ORDER BY start_ms DESC,id DESC LIMIT 1").fetchone()
    if trial is None:
        raise ValueError("Ein abgeschlossener Vierertakt-Tempotest fehlt.")
    models = {name: EventWeights(root / path) for name, path in {
        "meta": "pocket-direct-meta-sprint.npz", "personal": "pocket-direct-meta-personal-sprint.npz"}.items()}
    singles = [row[1:] for row in singles if row[0] in held]
    models_report = {}
    for name, model in models.items():
        timings = independent_offsets(singles, model)
        observed = [ms for times in timings.values() for ms in times]
        estimated = round(median(observed)) if observed else rhythm.TARGET_TAP_OFFSET_MS
        offsets = sorted(set((*OFFSETS_MS, estimated)))
        models_report[name] = {"reference_single_contact_ms": timings, "median_reference_offset_ms": estimated,
                               "trial": scan_trial(trial, model, offsets)}
    return {"protocol": "Same continuous band recording, fixed confidence and vocabulary. The offset based on separate "
                        "finger trials does not use phrase targets. Other offsets are exploratory. Reference beats "
                        "are prompts, not independent evidence that a specific finger was actually moved.",
            "models": models_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    for name, model in result["models"].items():
        print(name, model["median_reference_offset_ms"], model["trial"]["offsets_ms"], flush=True)


if __name__ == "__main__":
    main()
