"""Fit the Meta Sprint head from completed, cued single-finger rhythm recordings."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from . import pocket_rhythm as rhythm, signal
from .pocket_bench import SEED
from .pocket_calibration import adapt, examples
from .pocket_continuous import dossiers
from .pocket_event_signal import CausalEnvelope, DIRECT_MARGIN, DIRECT_THRESHOLD, FAST_MINIMUM_GAP, EventWeights
from .pocket_events import Cue, EventNetwork, Sequence, Session, events, export, fit, logits, prepare
from .pocket_signal import temporal_features


HOP_MS = 1000 * signal.HOP / signal.BAND_HZ


def decode_round(ident, pattern, interval, raw):
    expected = rhythm.PATTERNS[pattern]
    standardized = np.frombuffer(raw, dtype="<u2").reshape(-1, 8)
    quiet_stop = round((rhythm.LEAD_MS - 150) * signal.BAND_HZ / 1000 / signal.HOP) * signal.HOP
    quiet = standardized[:quiet_stop]
    blocks = standardized[:len(standardized) // signal.HOP * signal.HOP]
    envelopes = temporal_features(blocks)[:, :8]
    baseline = np.quantile(envelopes[:quiet_stop // signal.HOP], .42, axis=0)
    activity = np.sort(envelopes - baseline, axis=1)[:, -3:].mean(axis=1)
    activity = np.convolve(activity, [.2, .6, .2], mode="same")
    rests = range(16, 44)
    calm = min(rests, key=lambda position: activity[position - 6:position + 7].mean())
    cues = [Cue("rest", calm, calm - 6, calm + 7)]
    noise = max(.24, float(np.quantile(activity[8:48], .65)) + .15)
    for i, label in enumerate(expected):
        beat = (rhythm.LEAD_MS + interval * i) / HOP_MS
        lookback = -45 if pattern == "transitions" else 25
        left, right = round(beat + lookback / HOP_MS), round(beat + min(interval - 50, 255) / HOP_MS)
        if label == "rest":
            center = round(beat + min(interval * .42, 155) / HOP_MS)
            begin, end = max(left, center - 5), min(right, center + 6)
            if activity[begin:end].max(initial=0.) < noise:
                cues.append(Cue(label, center, begin, end))
            continue
        peak = left + int(np.argmax(activity[left:right]))
        if activity[peak] < noise:
            continue
        onset = peak
        while onset > max(left, peak - 7) and activity[onset - 1] > max(.13, .27 * activity[peak]):
            onset -= 1
        cues.append(Cue(label, onset, left, right))
    capture = Sequence(CausalEnvelope(quiet).batch(blocks), tuple(cues), blocks, quiet)
    return Session("live-rhythm", ident, (capture,), len(expected) + 1 - len(cues))


def rounds(database):
    selected = defaultdict(list)
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,pattern,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE pattern IN ('index','middle') AND posture='frei' AND interval=400 "
                          "AND raw IS NOT NULL AND report IS NOT NULL ORDER BY start_ms DESC,id DESC").fetchall()
    for ident, label, interval, start, raw in rows:
        if len(selected[label]) >= 3:
            continue
        session = decode_round(ident, label, interval, raw)
        if len(session.sequences[0].cues) > 4:
            selected[label].append((start, interval, session))
        if all(len(selected[name]) >= 3 for name in ("index", "middle")):
            break
    if any(len(selected[label]) < 2 for label in ("index", "middle")):
        raise ValueError("Für Training und Prüfung fehlen getrennte, abgeschlossene Zeige- und Mittelfinger-Runden.")
    calibration = [item[2] for group in selected.values() for item in group[1:]]
    holdout = {label: selected[label][0] for label in ("index", "middle")}
    return calibration, holdout


def measure(model, holdout):
    measured = {}
    for label, (start, interval, session) in holdout.items():
        expected = rhythm.PATTERNS[label]
        stamps = [start + interval * i for i in range(len(expected))]
        trace = logits(model, session.sequences[0].signals)
        found = [{"label": lab, "time_ms": start - rhythm.LEAD_MS + position * HOP_MS}
                 for position, lab, _ in events(trace, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=FAST_MINIMUM_GAP)]
        measured[label] = {**rhythm.metrics(expected, stamps, found, interval), "id": session.ident}
    return measured


def transition_fit(root, posture, destination):
    fitted = []
    with closing(sqlite3.connect((root / "pocket.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE pattern='transitions' AND posture=? AND raw IS NOT NULL AND report IS NOT NULL "
                          "ORDER BY start_ms DESC,id DESC", (posture,)).fetchall()
    for ident, interval, start, raw in rows:
        session = decode_round(ident, "transitions", interval, raw)
        counts = Counter(cue.label for cue in session.sequences[0].cues)
        if all(counts[label] >= 3 for label in ("index", "middle", "rest")):
            fitted.append((session, interval, start, counts))
            if len(fitted) == 3:
                break
    if not fitted:
        raise ValueError("Für das Mischtraining fehlt eine klare markierte Runde mit Zeige, Mitte und Pausen.")
    names = ("pocket-direct-meta-personal-sprint.npz", "pocket-direct-meta-sprint.npz")
    base = next((root / name for name in names if (root / name).is_file()), None)
    if base is None:
        raise ValueError("Für das Mischtraining fehlt das Meta-Basismodell.")
    weights = EventWeights(base).weights
    net = EventNetwork()
    net.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items() if key not in ("mean", "scale")})
    sessions = [item[0] for item in fitted]
    export(fit(sessions, SEED, initial=net.state_dict()), sessions, destination)
    return {"posture": posture, "initialized_from": base.name,
            "calibration": [{"id": case.ident, "interval_ms": interval, "start_ms": start, "cues": dict(counts)}
                            for case, interval, start, counts in fitted]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--beat", type=Path)
    parser.add_argument("--transitions", metavar="POSTURE")
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--save", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.transitions:
        result = transition_fit(args.root, args.transitions, args.save)
        pending = args.report.with_suffix(".pending")
        pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        pending.replace(args.report)
        print(json.dumps(result))
        return
    if args.beat is None:
        parser.error("--beat is required for single-finger calibration")
    calibration, holdout = rounds(args.root / "pocket.sqlite3")
    weights = EventWeights(args.root / "pocket-direct-meta-sprint.npz").weights
    net = EventNetwork()
    net.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items() if key not in ("mean", "scale")})
    base = net.eval(), weights["mean"], weights["scale"]
    historic = []
    for row in dossiers(args.beat, args.root.parent):
        try:
            historic.append(prepare(*row))
        except signal.SignalError:
            continue
    local = Session("live-rhythm", "calibration", tuple(seq for case in calibration for seq in case.sequences), 0)
    candidates = {"meta_125ms": base, "head": adapt(base, local, examples(historic), SEED, top_layer=False),
                  "head_and_layer": adapt(base, local, examples(historic), SEED, top_layer=True),
                  "personal_only": fit([local], SEED),
                  "personalized_meta": fit([local], SEED, initial=net.state_dict())}
    validation = {name: measure(candidate, holdout) for name, candidate in candidates.items()}
    # Prefer keeping both fingers usable; among similarly balanced results, prefer fewer extras.
    def preference(result):
        return (min(row["correct"] for row in result.values()), sum(row["correct"] for row in result.values()),
                -sum(row["extra"] + row["wrong"] for row in result.values()))
    winner = max(validation, key=lambda name: preference(validation[name]))
    if winner != "meta_125ms":
        export(candidates[winner], [local], args.save)
    result = {"calibration": [{"id": s.ident, "marked_contacts": len(s.sequences[0].cues) - 1} for s in calibration],
              "validation": validation, "selected": winner, "posture": "frei"}
    pending = args.report.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.report)
    print(json.dumps({name: {label: {k: row[k] for k in ("correct", "wrong", "missed", "extra")}
                             for label, row in values.items()} for name, values in validation.items()}))
    print(winner)


if __name__ == "__main__":
    main()
