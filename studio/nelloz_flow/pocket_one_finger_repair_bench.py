"""Replay stricter one-beat repair rules against finger contacts and unrelated movement."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from . import pocket_code, pocket_one_finger as single, pocket_rhythm as rhythm
from .pocket_clocked import STEP_MS
from .pocket_event_signal import EventWeights
from .pocket_one_finger_bench import TRIALS, extract, sample_beats
from .pocket_wrist_bench import MODEL_NAMES, SECTIONS, from_event_weights, wrist_recordings


THRESHOLD = single.DEFAULT_THRESHOLD
REPAIR_BAND = .12
INTERVAL = rhythm.TEXT_INTERVAL_MS


def decode_variants(scores):
    corrected = single.decode(scores)
    exact = single.decode(scores, exact=True)
    active = scores >= THRESHOLD
    expected = single.WORDS[corrected.clip(min=0)]
    differs = active != expected
    near = ~(differs & (abs(scores - THRESHOLD) > REPAIR_BAND)).any(axis=-1)
    strong = ((scores >= THRESHOLD + REPAIR_BAND) & (expected == 1)).sum(axis=-1) >= 2
    accepted = corrected >= 0
    return {"exact": exact, "any_single_error": corrected,
            "near_threshold": np.where(accepted & near, corrected, -1),
            "near_and_two_strong": np.where((exact >= 0) | (accepted & near & strong), corrected, -1)}


def measured_words(root, model_names=None):
    calibration = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    fit_ids = {row["id"] for row in calibration["calibration"]}
    selected_ids = {row["id"] for row in calibration["validation"][calibration["selected"]].values()}
    database = (root / "pocket.sqlite3").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE pattern='index' AND posture='frei' AND raw IS NOT NULL AND report IS NOT NULL "
                          "ORDER BY start_ms,id").fetchall()
    lengths = np.asarray([len(pocket_code.words(entry["text"])) for entry in single.catalog("de")])
    if model_names is None:
        model_names = {name: MODEL_NAMES[name] for name in ("meta", "personal")}
    results = {}
    for name, file in model_names.items():
        model = EventWeights(root / file)
        reported = []
        for row in rows:
            if row[0] in fit_ids:
                continue
            ident, phase, contact, rest = extract(row, model)
            rng = np.random.default_rng(1408)
            intended = rng.integers(len(lengths), size=TRIALS)
            marks = np.asarray(single.CODES)[intended]
            rate = 1000 / INTERVAL
            radius = min(7, round(INTERVAL * .35 / STEP_MS))
            samples = sample_beats(contact, rest, marks, rng, radius, 45)
            elapsed_s = TRIALS * single.BEATS / rate
            outputs = decode_variants(samples)
            scores = {}
            for mode, picked in outputs.items():
                matches = picked == intended
                scores[mode] = {"correct": int(matches.sum()), "wrong": int(((picked >= 0) & ~matches).sum()),
                                "rejected": int((picked < 0).sum()),
                                "simulated_correct_text_wpm": float(lengths[intended[matches]].sum() * 60 / elapsed_s)}
            reported.append({"id": ident, "role": "model_selection" if ident in selected_ids else "later_round",
                             "phase_estimated_ms": phase, "unique_cued_contacts": len(contact),
                             "variants": scores})
        results[name] = reported
    return results


def wrist_motion(root, source, model_names=None):
    people = json.loads((source / "fetch-summary.json").read_text(encoding="utf-8"))["completed"]
    if model_names is None:
        model_names = {name: MODEL_NAMES[name] for name in ("meta", "personal")}
    models = {name: from_event_weights(root / path) for name, path in model_names.items()}
    measured = {}
    for mapping in (0, 1):
        individual = {}
        totals = defaultdict(lambda: [{"blocks": 0, "phrases": 0} for _ in range(4)])
        for person in people:
            entries = []
            for stage, (_, detections) in wrist_recordings(source / person, models, mapping).items():
                motion = "neutral" if stage == SECTIONS[0] else "motion"
                for name, observed in detections.items():
                    # Measure one full independent grid for each of four starting phases.
                    start_ms = 1000.
                    end_ms = len(observed.scores) * STEP_MS
                    for phase_index, offset in enumerate(np.arange(4) * INTERVAL / 4):
                        n = int((end_ms - start_ms - offset) // (INTERVAL * single.BEATS))
                        if n <= 0:
                            continue
                        stamps = start_ms + offset + np.arange(n * single.BEATS) * INTERVAL
                        scores = rhythm.contact_windows(stamps, observed.scores, 0)
                        rows = decode_variants(scores[..., 0].max(axis=1).reshape(-1, single.BEATS))
                        counts = {mode: int((choice >= 0).sum()) for mode, choice in rows.items()}
                        entries.append({"stage": stage, "model": name, "phase_ms": float(offset),
                                        "blocks": n, "counts": counts})
                        for mode, count in counts.items():
                            result = totals[(motion, name, mode)][phase_index]
                            result["blocks"] += n
                            result["phrases"] += count
            individual[person] = entries
            print("untouched wrist recording", person, "channel subset", mapping, flush=True)
        aggregate = {}
        for (motion, model, mode), counts in totals.items():
            aggregate.setdefault(motion, {}).setdefault(model, {})[mode] = counts
        measured[str(mapping)] = {"totals": aggregate, "individual": individual}
    return measured


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--wrist-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        output = {"device_contact_replay": measured_words(args.root),
                  "continuous_wrist_noise": wrist_motion(args.root, args.wrist_source),
                  "simulated_phrases_per_round": TRIALS,
                  "timing_interval_ms": INTERVAL,
                  "repair_band_width_each_side": REPAIR_BAND,
                  "protocol": "Fixed candidate rules. Exact codes stay accepted in both proposed repair variants. "
                              "A corrected beat must lie within 0.12 of the current 0.60 decoder threshold. "
                              "The strictest repair also requires two unmodified expected contacts at 0.72. "
                              "Positive probes splice measured isolated free-hand contacts at 300 ms with up to 45 ms "
                              "synthetic jitter. No matched continuous text examples. Negative probes use eight new "
                              "continuous wrist-control participants held out of the preceding studies, on four "
                              "alternative clock phases and two alternative physical channel selections."}
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
