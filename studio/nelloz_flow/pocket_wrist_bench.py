"""Test contact detectors and a causal filter on labelled non-typing wrist movements."""

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy import signal as scipy_signal
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from . import pocket_rhythm as rhythm, signal
from .pocket_clocked import (CLOCKED_CODES, CLOCKED_TRIAL_THRESHOLD, SYMBOLS, beat_likelihoods, contact_evidence,
                             phrase_entries, rank_phrases, select_phrases)
from .pocket_event_signal import CausalEnvelope, DELAY, DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP, EventWeights
from .pocket_events import EventNetwork, events, logits
from .pocket_finger_bias_bench import load_trials
from .pocket_wrist_source import SECTIONS


MODEL_NAMES = {"meta": "pocket-direct-meta-sprint.npz", "local": "pocket-direct-sprint.npz",
               "personal": "pocket-direct-meta-personal-sprint.npz"}
STEP_MS = 1000 * signal.HOP / signal.BAND_HZ
SCORE_AT = (.50, .65, .80)
FIELDS = ("correct", "wrong", "missed", "extra", "rest_false")
PHRASES = len(phrase_entries("de"))
PHRASE_BEATS = 4


@dataclass(frozen=True)
class Proposal:
    signal_features: np.ndarray
    label: str
    time_ms: float


@dataclass(frozen=True)
class Detection:
    scores: np.ndarray
    contacts: list[Proposal]


def decode_bdf(blob, info):
    layout = info["samples_per_record"]
    starts = np.concatenate(([0], np.cumsum(layout)))
    raw = np.frombuffer(blob, dtype=np.uint8).reshape(-1, int(starts[-1]), 3)
    chosen = np.stack([raw[:, starts[c]:starts[c + 1]] for c in info["channel_map"]], axis=2)
    parts = chosen.astype(np.int32)
    values = parts[..., 0] + (parts[..., 1] << 8) + (parts[..., 2] << 16)
    signed = (values ^ 0x800000) - 0x800000
    return signed.reshape(-1, 16).astype(np.float32)


def phase_samples(directory, metadata, name):
    part = metadata["segments"][name]
    data = decode_bdf((directory / (name + ".bin")).read_bytes(), metadata["bdf"])
    sample_rate = metadata["bdf"]["rate"]
    start = round((part["onset"] - part["first_record"]) * sample_rate)
    stop = round((part["end"] - part["first_record"]) * sample_rate)
    subset = scipy_signal.resample_poly(data[start:stop], 128, 125, axis=0)
    return subset[:len(subset) // signal.HOP * signal.HOP]


def from_event_weights(path):
    artifact = EventWeights(path)
    weights = artifact.weights
    network = EventNetwork(outputs=len(weights["head.bias"]))
    network.load_state_dict({name: torch.from_numpy(value) for name, value in weights.items()
                             if name not in ("mean", "scale")}, strict=True)
    return network.eval(), weights["mean"], weights["scale"]


def proposal_features(envelope, position):
    end = position + DELAY + 1
    segment = envelope[end - 16:end, :8]
    # Ratios of the same recent signal limit dependence on sensor gain.
    energy = np.maximum(0, np.sort(segment, axis=1)[:, -3:].mean(axis=1))
    level = max(.01, float(energy.max()))
    normalized = energy / level
    spread = np.maximum(0, segment).mean(axis=1) / level
    return np.asarray((
        *normalized.reshape(4, 4).mean(axis=1),
        normalized.argmax() / 15,
        float((normalized >= .60).mean()),
        float(np.abs(np.diff(normalized)).mean()),
        float(spread[-8:].mean()),
    ))


def proposals(raw, baseline, model, start_ms=0., warmup_ms=0.):
    raw = raw[:len(raw) // signal.HOP * signal.HOP]
    start = int(np.ceil(warmup_ms / STEP_MS))
    features = CausalEnvelope(baseline).batch(raw[start * signal.HOP:])
    scores = logits(model, features)
    found = [Proposal(proposal_features(features, position), label, start_ms + (start + position) * STEP_MS)
             for position, label, _ in events(scores, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP)]
    return Detection(np.pad(contact_evidence(scores), ((start, 0), (0, 0))), found)


def model_trials(root, by_capture):
    training = []
    testing = []
    for i, batch in enumerate(load_trials(root)):
        for trial in batch:
            if trial.pattern not in rhythm.PATTERNS and not trial.pattern.startswith("phrase-"):
                continue
            expected, _, blocks = rhythm.scheduled(trial.pattern, trial.ident)
            if not expected or blocks:
                # The actual finger sequence is unconfirmed in from-memory trials.
                continue
            raw = np.frombuffer(trial.raw, dtype="<u2").reshape(-1, 8)
            quiet = raw[:round((rhythm.LEAD_MS - 150) * signal.BAND_HZ / 1000)]
            timing = [trial.start + i * trial.interval for i in range(len(expected))]
            found = proposals(raw, quiet, by_capture["meta"], trial.start - rhythm.LEAD_MS, rhythm.LEAD_MS - 750).contacts
            item = (trial.pattern, trial.interval, expected, timing, found)
            (training if i == 0 else testing).append(item)
    if not training or not testing:
        raise ValueError("Für den Filter fehlen getrennte, markierte Meta-Band-Rohmitschnitte.")
    return training, testing


def positive_indices(expected, stamps, found, interval):
    times = np.asarray([event.time_ms for event in found])
    available = set()
    for label, cue in zip(expected, stamps, strict=True):
        if label == "rest" or not len(times):
            continue
        distances = abs(times - cue - rhythm.TARGET_TAP_OFFSET_MS)
        candidate = int(np.argmin(distances))
        if distances[candidate] <= min(210, interval * .44):
            available.add(candidate)
    return available


def teach(trials, nuisance):
    retail = {0: [], 1: []}
    for _, interval, expected, stamps, found in trials:
        chosen = positive_indices(expected, stamps, found, interval)
        for i, event in enumerate(found):
            retail[int(i in chosen)].append(event.signal_features)
    if not retail[0] or not retail[1] or not nuisance:
        raise ValueError("Zu wenige markierte Kontakte und Fremdbewegungen für das Filtertraining.")
    train_count = {"retail_accepted_timing": len(retail[1]), "retail_other": len(retail[0]), "research_wrist": len(nuisance)}
    data = np.asarray(retail[1] + retail[0] + nuisance)
    y = np.asarray([1] * len(retail[1]) + [0] * (len(retail[0]) + len(nuisance)))
    # Match the total positive/negative weight. Keep real retail errors in half the negative weight.
    weights = np.repeat([24 / len(retail[1]), 12 / len(retail[0]), 12 / len(nuisance)],
                        [len(retail[1]), len(retail[0]), len(nuisance)])
    guard = make_pipeline(StandardScaler(), LogisticRegression(C=.25, random_state=13))
    guard.fit(data, y, logisticregression__sample_weight=weights, standardscaler__sample_weight=weights)
    return guard, train_count


def wrist_recordings(directory, models, step):
    file = directory / "ranges.json"
    meta = json.loads(file.read_text(encoding="utf-8"))
    neutral = phase_samples(directory, meta, SECTIONS[0])
    rate = signal.BAND_HZ
    baseline = neutral[rate:2 * rate, step::2]
    if len(baseline) < rate:
        raise ValueError(f"{directory.name}: missing neutral baseline")
    readings = {}
    for name in meta["segments"]:
        full = neutral if name == SECTIONS[0] else phase_samples(directory, meta, name)
        # Use a neutral reference and discard the stage transitions at the boundaries.
        data = full[(2 * rate if name == SECTIONS[0] else rate):-rate, step::2]
        found = {key: proposals(data, baseline, model) for key, model in models.items()}
        seconds = (len(data) // signal.HOP - 30) * STEP_MS / 1000
        readings[name] = (seconds, found)  # Account for the model's initial context.
    return readings


def guarded(events, guard, threshold):
    if not events:
        return events
    trust = guard.predict_proba(np.asarray([event.signal_features for event in events]))[:, 1]
    return [event for event, keep in zip(events, trust >= threshold, strict=True) if keep]


def phrase_choices(stamps, observed, start, interval, guard):
    rows = rhythm.contact_windows(stamps, observed.scores, start)
    weights = beat_likelihoods(rows).reshape(-1, PHRASE_BEATS, len(SYMBOLS))
    decoded = select_phrases(rank_phrases(weights), CLOCKED_TRIAL_THRESHOLD)
    decoded = np.where(decoded < PHRASES, decoded, -1)
    results = {"baseline": decoded}
    for label, contacts in (("require_two_events", observed.contacts),
                            ("require_two_guarded_events", guarded(observed.contacts, guard, .50))):
        marked = decoded.copy()
        for index in np.flatnonzero(marked >= 0):
            expected = CLOCKED_CODES[marked[index]]
            first = index * PHRASE_BEATS
            matches = sum(
                symbol != 0 and any(e.label == SYMBOLS[symbol] and
                                    abs(e.time_ms - cue - rhythm.TARGET_TAP_OFFSET_MS) <= interval * .44
                                    for e in contacts)
                for symbol, cue in zip(expected, stamps[first:first + PHRASE_BEATS], strict=True)
            )
            if matches < 2:
                marked[index] = -1
        results[label] = marked
    return results


def unprompted_phrases(observed, guard):
    trials = {}
    for interval in (300, 400):
        stamps = np.arange(1000, len(observed.scores) * STEP_MS - 300, interval)
        stamps = stamps[:len(stamps) // PHRASE_BEATS * PHRASE_BEATS]
        if not len(stamps):
            continue
        signals = phrase_choices(stamps, observed, 0, interval, guard)
        trials[str(interval)] = {"blocks": len(stamps) // PHRASE_BEATS,
                                 "emitted": {name: int((values >= 0).sum()) for name, values in signals.items()}}
    return trials


def retail_phrases(root, model, guard):
    database = (root / "pocket.sqlite3").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,pattern,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE (pattern LIKE 'phrase-%' OR pattern LIKE 'guided-phrase-%') "
                          "AND raw IS NOT NULL AND report IS NOT NULL ORDER BY start_ms,id").fetchall()
    measured = []
    for ident, pattern, interval, start, raw in rows:
        cues, _, blocks = rhythm.scheduled(pattern, ident)
        stamps = [start + i * interval for i in range(len(cues))]
        expected = np.asarray([CLOCKED_CODES.index(tuple(map(SYMBOLS.index, cues[i:i + PHRASE_BEATS])))
                               for i in range(0, len(cues), PHRASE_BEATS)])
        data = np.frombuffer(raw, dtype="<u2").reshape(-1, 8)
        neutral = data[:round((rhythm.LEAD_MS - 150) * signal.BAND_HZ / 1000)]
        origin = start - rhythm.LEAD_MS
        observed = proposals(data, neutral, model, origin, rhythm.LEAD_MS - 750)
        candidates = phrase_choices(stamps, observed, origin, interval, guard)
        metrics = {name: {"correct": int((picked == expected).sum()),
                          "wrong": int(((picked >= 0) & (picked != expected)).sum()),
                          "rejected": int((picked < 0).sum())} for name, picked in candidates.items()}
        measured.append({"pattern": pattern, "interval_ms": interval, "reference_blocks": len(expected),
                         "from_memory": bool(blocks and pattern not in rhythm.GUIDED_CLOCKED_TEXT), "metrics": metrics})
    return measured


def compare_retail(trials, guard):
    totals = {"baseline": Counter(), **{str(t): Counter() for t in SCORE_AT}}
    parts = []
    for name, interval, expected, stamps, found in trials:
        options = {"baseline": found, **{str(t): guarded(found, guard, t) for t in SCORE_AT}}
        comparisons = {}
        for variant, selected in options.items():
            score = rhythm.metrics(expected, stamps, [dict(label=e.label, time_ms=e.time_ms) for e in selected], interval)
            comparisons[variant] = {key: score[key] for key in FIELDS}
            totals[variant].update(comparisons[variant])
        parts.append({"pattern": name, "results": comparisons})
    return {"totals": totals, "recordings": parts}


def benchmark(root, source):
    model = {name: from_event_weights(root / filename) for name, filename in MODEL_NAMES.items()}
    people = json.loads((source / "fetch-summary.json").read_text(encoding="utf-8"))["completed"]
    splits = {"train": people[::2], "test": people[1::2]}
    train, test = model_trials(root, model)
    negative = []
    for person in splits["train"]:
        for stage, (_, result) in wrist_recordings(source / person, {"meta": model["meta"]}, 0).items():
            if stage != SECTIONS[0]:
                proposals_at_stage = result["meta"].contacts
                negative.extend(event.signal_features for event in proposals_at_stage[:40])
    guard, train_count = teach(train, negative)
    held = {}
    for step in (0, 1):
        totals = {}
        measurements = {}
        for person in splits["test"]:
            stats = {}
            for stage, (seconds, result) in wrist_recordings(source / person, model, step).items():
                counts = {name: len(row.contacts) for name, row in result.items()}
                counts.update({f"meta_guard_{t}": len(guarded(result["meta"].contacts, guard, t)) for t in SCORE_AT})
                emitted_phrases = unprompted_phrases(result["meta"], guard)
                clocks = {name: rhythm.phrase_false_activations(observed.scores, 0, 1000, len(observed.scores) * STEP_MS - 1000)
                          for name, observed in result.items()}
                stats[stage] = {"seconds": seconds, "emitted": counts, "phrases": emitted_phrases,
                                "clock_offsets": clocks}
                if stage not in totals:
                    totals[stage] = {"seconds": 0.0, "emitted": Counter(), "phrases": {}}
                totals[stage]["seconds"] += seconds
                totals[stage]["emitted"].update(counts)
                for interval, record in emitted_phrases.items():
                    aggregate = totals[stage]["phrases"].setdefault(interval, {"blocks": 0, "emitted": Counter()})
                    aggregate["blocks"] += record["blocks"]
                    aggregate["emitted"].update(record["emitted"])
            measurements[person] = stats
            print("held-out wrist", person, "channel shift", step, flush=True)
        held[str(step)] = {"totals": totals, "individual": measurements}
    return {"wrist_held": held, "retail_held": compare_retail(test, guard),
            "retail_phrases": retail_phrases(root, model["meta"], guard),
            "research_people": splits, "filter_training_proposals": train_count,
            "protocol": "Original 2 kHz BDF data resampled to 2048 Hz. Native signed ADC counts. "
                        "Even channels match the earlier 8-of-16 Meta transfer; odd channels check sensitivity. "
                        "Recorded neutral segments define the baseline; no simulated walking or pocket measurements. "
                        "The guard uses only signal features available at the time the contact is proposed. "
                        "Different people are used for wrist training and testing. Real cued retail contacts from "
                        "the first newer recording group train the filter; later cued rounds test it. No training "
                        "or contact-level scoring on from-memory text trials. Phrase scoring renders only the six "
                        "learned outputs. The independent pace grid on unprompted lab motion starts at one second "
                        "in each recorded stage and uses the same decoding rules as the prompt-based band test."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        result = benchmark(args.root, args.source)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
