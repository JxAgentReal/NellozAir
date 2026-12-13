"""Estimate seven-beat single-finger codes from later recorded contact rounds."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from statistics import median

import numpy as np

from . import pocket_code, pocket_one_finger, pocket_rhythm as rhythm
from .pocket_clock_phase_bench import read_span, trace
from .pocket_clocked import STEP_MS, smooth_contact
from .pocket_event_signal import DELAY, EventWeights


RATES = (2.5, 3.0, 3.3, 4.)
TRIALS = 4800


def extract(trial, model, phase_override=None):
    ident, interval, start, raw = trial
    span = read_span(start, raw)
    probabilities, events = trace(span, start, model)
    stamps = [start + i * interval for i in range(8)]
    stats = rhythm.metrics(("index",) * 8, stamps, events, interval)
    marked = [row["reaction_ms"] for row in stats["attempts"] if row["observed"] == "index"]
    phase = phase_override if phase_override is not None else (round(median(marked)) if marked else 100)
    # Keep samples at fixed scheduled contacts even if the detector entirely missed them.
    centers = np.rint((np.asarray(stamps) + phase - span.start_ms) / STEP_MS).astype(int) + DELAY
    reference = np.arange(-12, 13)
    recordings = probabilities[centers[:, None] + reference]
    # Quiet reference comes from the lead before the first cued movement in the same round.
    quiet = probabilities[43:63]
    background = np.stack([np.pad(quiet, ((i, 5 - i), (0, 0)), mode="edge") for i in range(6)])
    return ident, phase, smooth_contact(recordings), smooth_contact(background)


def sample_beats(contact, quiet, codes, generator, radius, jitter):
    shape = codes.shape
    activity = np.where(codes[..., None, None],
                        contact[generator.integers(len(contact), size=shape)],
                        quiet[generator.integers(len(quiet), size=shape)])
    shifts = np.rint(generator.uniform(-jitter, jitter, size=shape) / STEP_MS).astype(int)
    center = (activity.shape[-2] // 2 - shifts * codes)[..., None]
    sample_indexes = center + np.arange(-radius, radius + 1)
    return np.take_along_axis(activity[..., 0], sample_indexes, axis=-1).max(axis=-1)


def simulate(sample, rate, jitter):
    _, _, contact, quiet = sample
    rng = np.random.default_rng(1408)
    n = len(pocket_one_finger.CODES) - 1
    intended = rng.integers(n, size=TRIALS)
    marked = np.asarray(pocket_one_finger.CODES)[intended]
    radius = min(7, round(1000 / rate * .35 / STEP_MS))
    scores = sample_beats(contact, quiet, marked, rng, radius, jitter)
    silence = sample_beats(contact, quiet, np.zeros_like(marked), rng, radius, 0)
    elapsed = TRIALS * pocket_one_finger.BEATS / rate
    outcomes = {}
    for mode, exact in (("exact", True), ("correct_one", False)):
        written = pocket_one_finger.decode(scores, exact=exact)
        idle = pocket_one_finger.decode(silence, exact=exact)
        right = written == intended
        misread = (written >= 0) & ~right
        speeds = {}
        for language in ("de", "en"):
            lengths = np.asarray([len(pocket_code.words(entry["text"])) for entry in pocket_one_finger.catalog(language)])
            speeds[language] = round(60 * float(lengths[intended[right]].sum()) / elapsed, 2)
        outcomes[mode] = {"correct": int(right.sum()), "wrong": int(misread.sum()),
                          "rejected": int((written < 0).sum()), "idle_outputs": int((idle >= 0).sum()),
                          "simulated_correct_text_wpm": speeds}
    return outcomes


def evaluate(root):
    models = {n: EventWeights(root / f"pocket-direct-{n}-sprint.npz") for n in ("meta", "meta-personal")}
    calibration = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    past = {row["id"] for row in calibration["calibration"]}
    selected = {row["id"] for row in calibration["validation"][calibration["selected"]].values()}
    with closing(sqlite3.connect((root / "pocket.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        trials = db.execute("SELECT id,interval,start_ms,raw FROM rhythm_trials "
                            "WHERE pattern='index' AND posture='frei' AND raw IS NOT NULL AND report IS NOT NULL "
                            "ORDER BY start_ms,id").fetchall()
    usable = [row for row in trials if row[0] not in past]
    if not usable:
        raise ValueError("Eine getrennt aufgezeichnete Zeigefingerrunde fehlt.")
    results = {}
    for name, model in models.items():
        results[name] = []
        for trial in usable:
            sample = extract(trial, model)
            results[name].append({"id": sample[0], "estimated_phase_ms": sample[1],
                                  "role": "model_selection" if sample[0] in selected else "later_round",
                                  "recorded_contacts": len(sample[2]), "simulations": {
                                      str(rate): {str(jitter): simulate(sample, rate, jitter) for jitter in (0, 45)}
                                      for rate in RATES}})
    return {"protocol": "Conditional replay from genuine free-hand single-finger cues. Each simulated run resamples active "
                        "epochs and overlapping lead-in windows within one round. The signal is not a continuous gesture sequence "
                        "at the simulated tempo. No walking, position change, phrase entry, cognitive overhead, or correction.",
            "trials_per_simulation": TRIALS, "models": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.root)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    for name, rounds in report["models"].items():
        for row in rounds:
            print(name, row["role"], row["simulations"]["3.3"]["45"])
