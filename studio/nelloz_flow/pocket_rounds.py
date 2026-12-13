"""Fit from consented Pocket rounds and score untouched positions by posture."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from . import signal
from .pocket_bench import SEED, THREE, Trial, aggregate, local_trials, save_model
from .pocket_continuous import dossiers
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP, EventGate, EventWeights
from .pocket import short_training_rounds
from .pocket_events import OTHER, EventNetwork, Session, assigned_contacts, captured_cue, encode_pairs, export, fit, prepare, score, supervision
from .pocket_calibration import adapt, align_sequence, examples, select_rotation
from .pocket_signal import LOCAL, PocketModel


def rounds(database):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT r.donning, r.role, r.posture, t.label, t.raw, s.had_activation "
            "FROM takes AS t JOIN rounds AS r ON r.id=t.round_id "
            "LEFT JOIN cue_spans AS s ON s.round_id=t.round_id AND s.position=t.position "
            "ORDER BY r.created, t.position"
        ).fetchall()
    data = defaultdict(list)
    modes = {}
    for donning, role, posture, label, values, activation in rows:
        if modes.setdefault(donning, role) != role:
            raise ValueError(f"Sitz {donning!r} ist in Training und Test eingetragen.")
        raw = np.frombuffer(values, dtype="<u2").reshape(-1, 8)
        data[role].append((Trial(donning, label, raw), posture, activation))
    return data


def evaluate(cases, model):
    labels = model.labels
    data = defaultdict(list)
    for trial, posture, activation in cases:
        if trial.label not in labels:
            continue
        guess = model.classify(trial.samples)["label"] if activation != 0 or trial.label == "rest" else "uncertain"
        result = (labels.index(trial.label), labels.index(guess) if guess in labels else len(labels), trial.group)
        data[posture].append(result)
    report = {}
    for posture, values in sorted(data.items()):
        truth, predictions, groups = map(np.asarray, zip(*values, strict=True))
        accepted = predictions != len(labels)
        score = aggregate(truth, predictions, groups, labels)
        score["coverage"] = float(accepted.mean())
        score["accepted_accuracy"] = float(np.mean(truth[accepted] == predictions[accepted])) if any(accepted) else None
        score["windows"] = len(truth)
        score["donnings"] = len(set(groups))
        report[posture] = score
    return {"labels": labels, "by_posture": report}


def timed_rounds(database, round_id=None):
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='cue_rest'").fetchone():
            return {}
        rows = db.execute(
            "SELECT r.donning, r.role, r.posture, t.label, t.cue_ms, c.had_activation, t.raw, "
            "q.start_ms, q.raw, c.start_ms, c.raw FROM takes AS t JOIN rounds AS r ON r.id=t.round_id "
            "JOIN cue_spans AS c ON c.round_id=t.round_id AND c.position=t.position "
            "JOIN cue_rest AS q ON q.round_id=t.round_id AND q.position=t.position "
            "WHERE t.label IN ('index', 'middle', 'rest') AND (? IS NULL OR r.id=?) "
            "ORDER BY r.created,t.position", (round_id, round_id)
        ).fetchall()
    result = defaultdict(lambda: defaultdict(list))
    for sit, role, posture, label, cue_ms, active, cropped, quiet_start, quiet, span_start, span in rows:
        readings = [np.frombuffer(value, dtype="<u2").reshape(-1, 8) for value in (cropped, quiet, span)]
        sequence = captured_cue(label, cue_ms, active, readings[0], quiet_start, readings[1], span_start, readings[2])
        if sequence is not None:
            result[role][(sit, posture)].append(sequence)
    return result


def direct_fit(data, beat, root):
    groups = [Session(donning, posture, tuple(sequences), 0)
              for (donning, posture), sequences in data.get("train", {}).items()]
    covered = {cue.label for group in groups for sequence in group.sequences
               if supervision(sequence) for cue in sequence.cues}
    if covered != set(THREE):
        return "missing_labelled_timelines"
    historical = []
    if beat:
        for row in dossiers(beat, root.parent):
            try:
                report = prepare(*row)
            except signal.SignalError:
                continue
            historical.append(report)
    cases = historical + groups * 2  # give the new user recordings more weight than the older captures
    fitted = fit(cases, SEED)
    export(fitted, cases, root / "pocket-candidate-direct-sprint.npz")
    if "ring" in {cue.label for group in groups for sequence in group.sequences for cue in sequence.cues}:
        ring_cases = [encode_pairs(session, ("index", "ring")) for session in cases]
        export(fit(ring_cases, SEED), ring_cases, root / "pocket-candidate-index-ring.npz")
        guard_labels = (*THREE, OTHER)
        if any((target == len(guard_labels) - 1).any() for session in ring_cases
               for sequence in session.sequences for _, target in supervision(sequence, guard_labels)):
            guard = fit(ring_cases, SEED, labels=guard_labels)
            export(guard, ring_cases, root / "pocket-candidate-index-ring-foreign.npz")
    return "candidate_saved"


def direct_test(data, path, fingers=("index", "middle")):
    model = EventWeights(path)
    by_posture = defaultdict(Counter)
    for (_, posture), sequences in data.get("test", {}).items():
        if fingers[1] == "ring":
            sequences = encode_pairs(Session("test", posture, tuple(sequences), 0), fingers).sequences
        for sequence in sequences:
            gate = EventGate(sequence.quiet, model, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP)
            observed = []
            if len(sequence.signals) * signal.HOP > len(sequence.raw):
                raise ValueError("Unvollständiges Rohsignal für den Ereignistest.")
            for offset in range(0, len(sequence.raw), signal.HOP):
                candidate = gate.push(sequence.raw[offset:offset + signal.HOP])
                if candidate is not None:
                    observed.append((candidate["position"], candidate["label"], candidate["score"]))
            by_posture[posture].update(score(sequence, observed))
            if fingers[1] == "ring":
                for cue, candidates in assigned_contacts(sequence, observed):
                    if cue.label == OTHER:
                        by_posture[posture]["other_contacts"] += 1
                        by_posture[posture]["other_triggered"] += int(bool(candidates))
    return dict(by_posture)


def short_fit(database, beat, root):
    base_path = root / "pocket-direct-meta-sprint.npz"
    if not base_path.is_file():
        raise ValueError("Für die Kurzkalibrierung fehlt das getestete Sprint-Basismodell.")
    if beat is None:
        raise ValueError("Für die Kurzkalibrierung fehlen historische Rohmitschnitte.")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        completed = short_training_rounds(db)
    if not completed:
        raise ValueError("Keine abgeschlossene Sprint-Kalibrierung vorhanden.")
    ident, posture, donning = completed[0]
    captured = timed_rounds(database, ident).get("train", {}).get((donning, posture), ())
    labels = Counter(cue.label for sequence in captured if supervision(sequence) for cue in sequence.cues)
    if any(labels[label] != 4 for label in THREE):
        raise ValueError("Die Sprint-Kalibrierung enthält unvollständige Rohdaten.")
    historical = []
    for row in dossiers(beat, root.parent):
        try:
            historical.append(prepare(*row))
        except signal.SignalError:
            continue
    weights = EventWeights(base_path).weights
    net = EventNetwork()
    net.load_state_dict({key: torch.from_numpy(value) for key, value in weights.items()
                         if key not in ("mean", "scale")})
    base = (net.eval(), weights["mean"], weights["scale"])
    calibration = Session(donning, ident, tuple(captured), 0)
    historical_examples = examples(historical)
    adapted = adapt(base, calibration, historical_examples, SEED, top_layer=False)
    export(adapted, [calibration], root / "pocket-candidate-direct-sprint.npz")
    shift, alignment = select_rotation(base, calibration)
    mapped = replace(calibration, sequences=tuple(align_sequence(seq, shift) for seq in calibration.sequences))
    alternative = adapt(base, mapped, historical_examples, SEED, top_layer=False) if shift else adapted
    export(alternative, [calibration], root / "pocket-candidate-aligned-sprint.npz", channel_shift=shift)
    return {"state": "short_candidate_saved", "source_round": ident, "posture": posture, "donning": donning,
            "channel_shift": shift, "calibration_log_scores": alignment}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--beat", type=Path)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--fit", action="store_true", help="Write candidate weights using training rounds only.")
    actions.add_argument("--short-fit", action="store_true", help="Adapt the direct Sprint head on the last short training round.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    data = rounds(args.root / "pocket.sqlite3")
    timed = timed_rounds(args.root / "pocket.sqlite3")
    adapt = None
    if args.fit:
        if not data["train"]:
            parser.error("Es fehlen neue Pocket-Trainingsbeispiele.")
        trials = [record[0] for record in data["train"]]
        if args.beat:
            trials.extend(local_trials(args.beat))
        if not all(any(t.label == label for t in trials) for label in LOCAL):
            parser.error("In den Trainingsrunden fehlt mindestens eine Klasse.")
        save_model(trials, args.root / "pocket-candidate.pt", LOCAL)
        save_model(trials, args.root / "pocket-candidate-sprint.pt", THREE)
        save_model(trials, args.root / "pocket-candidate-peak-sprint.pt", THREE, augment=True)
        adapt = direct_fit(timed, args.beat, args.root)
    elif args.short_fit:
        adapt = short_fit(args.root / "pocket.sqlite3", args.beat, args.root)
    models = {}
    for name in ("pocket-tcn", "pocket-tcn-sprint", "pocket-peak-sprint", "pocket-meta-peak-sprint",
                 "pocket-candidate", "pocket-candidate-sprint", "pocket-candidate-peak-sprint"):
        path = args.root / (name + ".npz")
        if path.is_file():
            models[name] = evaluate(data["test"], PocketModel(path))
    direct = {name: direct_test(timed, args.root / (name + ".npz"))
              for name in ("pocket-direct-sprint", "pocket-candidate-direct-sprint", "pocket-direct-meta-sprint",
                           "pocket-candidate-aligned-sprint")
              if (args.root / (name + ".npz")).is_file()}
    for name in ("pocket-direct-index-ring", "pocket-candidate-index-ring",
                 "pocket-direct-index-ring-foreign", "pocket-candidate-index-ring-foreign"):
        path = args.root / (name + ".npz")
        if path.is_file():
            direct[name] = direct_test(timed, path, ("index", "ring"))
    output = {"train_windows": len(data["train"]), "test_windows": len(data["test"]),
              "state": "tested" if data["test"] else "no_user_test_data", "models": models,
              "timed_train_windows": sum(map(len, timed.get("train", {}).values())),
              "timed_test_windows": sum(map(len, timed.get("test", {}).values())), "event_fit": adapt,
              "event_models": direct}
    path = args.root / "benchmark-pocket-rounds.json"
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(path)
    print(output["state"])


if __name__ == "__main__":
    main()
