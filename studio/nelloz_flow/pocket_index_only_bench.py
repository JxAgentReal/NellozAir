"""Fit two-output detectors for an unobtrusive single contact on the actual Meta Band."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from . import pocket_rhythm as rhythm, signal
from .pocket_bench import SEED
from .pocket_clock_phase_bench import read_span, trace
from .pocket_continuous import dossiers
from .pocket_event_signal import CausalEnvelope, EventWeights
from .pocket_events import Cue, Sequence, Session, export, fit, prepare
from .pocket_finger_bias_bench import load_trials
from .pocket_one_finger_repair_bench import measured_words, wrist_motion
from .pocket_wrist_bench import MODEL_NAMES, phase_samples
from .pocket_wrist_source import SECTIONS


TARGET = ("rest", "index")
CANDIDATES = {"binary": "benchmark-model-index-only.npz",
              "binary_with_other_fingers": "benchmark-model-index-and-other-fingers.npz",
              "binary_with_wrist_control": "benchmark-model-index-and-wrist.npz"}


def training_sessions(beat, capture):
    results = []
    for row in dossiers(beat, capture):
        try:
            results.append(prepare(*row))
        except signal.SignalError:
            continue
    sources = {case.capture for case in results}
    if len(sources) < 2:
        raise ValueError("Für das Training fehlen zwei vollständige Rohmitschnitte.")
    return results


def with_other_fingers(session):
    sequences = tuple(replace(sequence, cues=tuple(
        cue if cue.label in TARGET else replace(cue, label="rest", cut=cue.onset - 4, stop=cue.onset + 13)
        for cue in sequence.cues)) for sequence in session.sequences)
    return replace(session, sequences=sequences)


def wrist_negatives(directory):
    people = json.loads((directory / "fetch-summary.json").read_text(encoding="utf-8"))["completed"][::2]
    sessions = []
    rate = signal.BAND_HZ
    for person in people:
        folder = directory / person
        meta = json.loads((folder / "ranges.json").read_text(encoding="utf-8"))
        start = phase_samples(folder, meta, SECTIONS[0])
        quiet = start[rate:2 * rate, ::2]
        sequences = []
        for stage in SECTIONS[1:]:
            if stage not in meta["segments"]:
                continue
            data = phase_samples(folder, meta, stage)[rate:-rate, ::2]
            envelope = CausalEnvelope(quiet).batch(data)
            # Cover each episode independently with positions fixed before the evaluation.
            points = np.linspace(60, len(envelope) - 25, 4)
            cues = tuple(Cue("rest", int(i), int(i) - 7, int(i) + 8) for i in points)
            sequences.append(Sequence(envelope, cues, data, quiet))
        sessions.append(Session("frl-wrist-bdf-v2", person, tuple(sequences), 0))
    return sessions


def scored_events(root, model_files):
    models = {name: EventWeights(root / path) for name, path in model_files.items()}
    totals = {name: Counter() for name in models}
    measured = []
    for group in load_trials(root):
        for trial in group:
            if trial.pattern not in ("index", "middle", "pairs", "alternating", "transitions-check") and not (
                    trial.pattern.startswith(("phrase-", "guided-phrase-"))):
                continue
            expected, _, blocks = rhythm.scheduled(trial.pattern, trial.ident)
            if blocks and trial.pattern not in rhythm.GUIDED_CLOCKED_TEXT:
                continue
            index_only = tuple("index" if cue == "index" else "rest" for cue in expected)
            stamps = [trial.start + i * trial.interval for i in range(len(expected))]
            span = read_span(trial.start, trial.raw)
            compared = {}
            for name, model in models.items():
                _, events = trace(span, trial.start, model)
                index = [row for row in events if row["label"] == "index"]
                result = rhythm.metrics(index_only, stamps, index, trial.interval)
                counts = {key: result[key] for key in ("correct", "missed", "extra", "rest_false", "rest_clean")}
                compared[name] = counts
                totals[name].update(counts)
            measured.append({"id": trial.ident, "pattern": trial.pattern, "interval_ms": trial.interval,
                             "counts": compared})
    return {"totals": totals, "recordings": measured}


def evaluate(root, beat, capture, wrist_train, wrist_test):
    historical = training_sessions(beat, capture)
    other_fingers = [with_other_fingers(row) for row in historical]
    external = wrist_negatives(wrist_train)
    training = {"binary": historical, "binary_with_other_fingers": other_fingers,
                "binary_with_wrist_control": [*other_fingers, *external]}
    evaluation_people = set(json.loads((wrist_test / "fetch-summary.json").read_text(encoding="utf-8"))["completed"])
    if evaluation_people & {row.ident for row in external}:
        raise ValueError("Trainings- und Testpersonen des Bewegungsvergleichs überschneiden sich.")
    for name, data in training.items():
        fitted = fit(data, SEED, labels=TARGET)
        export(fitted, data, root / CANDIDATES[name])
        print("trained", name, flush=True)
    weights = {"meta": MODEL_NAMES["meta"], "personal": MODEL_NAMES["personal"], **CANDIDATES}
    return {"training_ids": [row.ident for row in historical], "negative_motion_people": [row.ident for row in external],
            "motion_test_people": sorted(evaluation_people),
            "model_sha256": {name: hashlib.sha256((root / path).read_bytes()).hexdigest() for name, path in weights.items()},
            "actual_cued_index_events": scored_events(root, weights),
            "sampled_phrase_replay": measured_words(root, weights),
            "continuous_wrist_noise": wrist_motion(root, wrist_test, weights),
            "protocol": "Two-output causal index detector fit with historical labelled retail raw captures. "
                        "Later cued Meta Band rounds are used for independent event testing. Middle-finger, rest, "
                        "and instructed pauses are non-index beats. One variant adds the other finger cues as "
                        "explicit negatives. Another adds labelled continuous movements from eight FRL Wrist Control "
                        "participants. Different people provide the movement test. Phrase replay reuses isolated "
                        "real index windows with synthetic timing jitter, not continuous typing. The 125 ms event "
                        "gate is shared by all models in the cued index comparison."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--beat", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--wrist-train", type=Path, required=True)
    parser.add_argument("--wrist-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        measured = evaluate(args.root, args.beat, args.capture, args.wrist_train, args.wrist_test)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(measured, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    print(measured["actual_cued_index_events"]["totals"], flush=True)
