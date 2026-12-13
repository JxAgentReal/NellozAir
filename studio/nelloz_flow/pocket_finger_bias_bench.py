"""Replay Meta Band contact and text rounds with a short finger calibration."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from math import ceil
from pathlib import Path
import sqlite3

import numpy as np

from . import pocket_rhythm as rhythm
from .pocket_clock_phase_bench import read_span, trace
from .pocket_clocked import STEP_MS
from .pocket_event_signal import DELAY, DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP, EventFilter, EventWeights
from .pocket_live_calibration import decode_round


FINGERS = ("index", "middle")
MODELS = {"local": "pocket-direct-sprint.npz", "meta": "pocket-direct-meta-sprint.npz",
          "personal": "pocket-direct-meta-personal-sprint.npz"}
CONTACT_METRICS = ("correct", "wrong", "missed", "extra", "rest_false", "rest_clean")
PHRASE_METRICS = ("correct", "wrong", "rejected")


@dataclass(frozen=True)
class Trial:
    ident: str
    pattern: str
    interval: int
    start: int
    raw: bytes


def load_trials(root):
    history = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    old_ids = {row["id"] for row in history["calibration"]}
    old_ids.update(row["id"] for row in history["validation"][history["selected"]].values())
    with closing(sqlite3.connect((root / "pocket.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = [Trial(*row) for row in db.execute(
            "SELECT id,pattern,interval,start_ms,raw FROM rhythm_trials "
            "WHERE posture='frei' AND raw IS NOT NULL AND report IS NOT NULL ORDER BY start_ms,id")]
    previous = max(row.start for row in rows if row.ident in old_ids)
    groups = []
    for row in rows:
        if row.start <= previous:
            continue
        if not groups or row.start - groups[-1][-1].start > 600_000:
            groups.append([])
        groups[-1].append(row)
    return groups


def anchor_positions(trial):
    sequence = decode_round(trial.ident, trial.pattern, trial.interval, trial.raw).sequences[0]
    return tuple(cue.onset + DELAY for cue in sequence.cues if cue.label == trial.pattern)


def log_odds(p):
    return np.log(np.maximum(p[:, 0], 1e-5) / np.maximum(p[:, 1], 1e-5))


def calibrate(evidence):
    if any(len(evidence[name]) < 2 for name in FINGERS):
        return None
    centers = [float(np.mean(evidence[name])) for name in FINGERS]
    separation = centers[0] - centers[1]
    if separation < .8:
        return None
    # Shrink strongly towards the published model with only two examples per finger.
    bias = float(np.clip(-.25 * sum(centers), -1.5, 1.5))
    return {"finger_log_odds_bias": bias, "separation": separation,
            "anchor_log_odds": {name: labels.copy() for name, labels in evidence.items()}}


def apply_bias(trace, calibration):
    if calibration is None:
        return trace
    active = trace.sum(axis=1)
    index = 1 / (1 + np.exp(-log_odds(trace) - calibration["finger_log_odds_bias"]))
    return np.column_stack((active * index, active * (1 - index)))


def contact_result(trial, scores, expected, stamps, span_start):
    contact_filter = EventFilter(DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP)
    warmup = ceil((trial.start - span_start - 750) / STEP_MS)
    detected = []
    for i, row in enumerate(scores[warmup:], start=warmup):
        event = contact_filter.push(np.r_[max(0., 1 - row.sum()), row])
        if event is not None:
            detected.append({**event, "time_ms": span_start + (i - DELAY) * STEP_MS})
    result = rhythm.metrics(expected, stamps, detected, trial.interval)
    return {key: result[key] for key in CONTACT_METRICS}


def evaluate_trial(trial, scores, span_start):
    expected, phrase, blocks = rhythm.scheduled(trial.pattern, trial.ident)
    stamps = [trial.start + i * trial.interval for i in range(len(expected))]
    result = {"events": contact_result(trial, scores, expected, stamps, span_start)}
    if phrase is not None or blocks is not None:
        decoded = rhythm.score_clocked(expected, stamps, scores, span_start)
        result["phrases"] = {key: decoded[key] for key in PHRASE_METRICS}
        if blocks:
            score = rhythm.text_result(blocks, decoded["candidates"], rhythm.text_language(trial.pattern),
                                       len(expected) * trial.interval / 1000)
            result["text"] = {key: score[key] for key in ("correct_words", "correct_text_words_per_minute")}
    return result


def evaluate_model(root, name, filename, groups):
    path = root / filename
    model = EventWeights(path)
    total_events, total_phrases = {}, {}
    reports = []
    for group in groups:
        evidence = {finger: [] for finger in FINGERS}
        references, tested = [], []
        for trial in group:
            if trial.pattern not in (*FINGERS, "pairs", "alternating", "clocked", "transitions-check") and (
                    not trial.pattern.startswith("phrase-")):
                continue
            span = read_span(trial.start, trial.raw)
            scores, _ = trace(span, trial.start, model)
            if trial.pattern in FINGERS:
                positions = anchor_positions(trial)
                seen = evidence[trial.pattern]
                chosen = positions[:2 - len(seen)]
                for position in chosen:
                    section = scores[position:position + 5]
                    peak = section.sum(axis=1).argmax()
                    seen.append(float(log_odds(section[peak:peak + 1])[0]))
                if chosen:
                    references.append({"id": trial.ident, "finger": trial.pattern, "examples": len(chosen)})
                continue
            calibration = calibrate(evidence)
            unmodified = evaluate_trial(trial, scores, span.start_ms)
            calibrated = evaluate_trial(trial, apply_bias(scores, calibration), span.start_ms)
            variants = {"no_calibration": unmodified, "finger_bias": calibrated}
            for mode, report in variants.items():
                total_events.setdefault(mode, Counter()).update(report["events"])
                total_phrases.setdefault(mode, Counter()).update(report.get("phrases", {}))
            tested.append({"id": trial.ident, "pattern": trial.pattern, "interval_ms": trial.interval,
                           "calibration": calibration, "variants": variants})
        if tested:
            reports.append({"started_ms": group[0].start, "references": references, "tests": tested})
    return {"checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "groups": reports, "total_events": total_events, "total_phrases": total_phrases}


def benchmark(root):
    groups = load_trials(root)
    results = {name: evaluate_model(root, name, filename, groups) for name, filename in MODELS.items()}
    if not results["meta"]["groups"]:
        raise ValueError("Keine abgeschlossenen gemischten Runden nach der ursprünglichen Kalibrierung gefunden.")
    return {
        "protocol": "Real completed Meta Band rounds after the trials used to fit and choose the personal model. "
                    "Chronological groups are separated by gaps greater than ten minutes. Up to the first two "
                    "detectable contacts per finger in earlier single-finger rounds can calibrate only the "
                    "relative finger probability. Their contact onset is estimated from raw signal energy. "
                    "No mixed-round labels, outputs or samples are used to set the bias. Contact probability, "
                    "time offset, voting window and thresholds are held fixed. Prompt labels are the reference. "
                    "Electrode placement is not labelled. The included trials used a free hand.",
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.root)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    for name, report in result["results"].items():
        print(name, report["total_events"], report["total_phrases"])
