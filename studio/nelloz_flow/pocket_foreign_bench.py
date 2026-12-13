"""Compare explicit foreign-finger rejection with the existing two-finger detector."""

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import torch

from . import signal
from .pocket_bench import SEED
from .pocket_calibration import adapt, examples, first_labelled
from .pocket_clocked import foreign_evidence, veto_contact
from .pocket_continuous import dossiers
from .pocket_dense_bench import evaluate as replay_dense
from .pocket_event_signal import DELAY, DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP, THREE
from .pocket_events import FOREIGN, OTHER, assigned_contacts, beat_traces, encode_pairs, events, export, fit, logits, prepare, score


PAIR = ("index", "ring")
SCHEMES = {"pair_only": THREE, "one_foreign": (*THREE, OTHER), "two_foreign": (*THREE, *FOREIGN)}


def collapse_foreign(session):
    return replace(session, sequences=tuple(replace(sequence, cues=tuple(
        replace(cue, label=OTHER) if cue.label in FOREIGN else cue for cue in sequence.cues))
        for sequence in session.sequences))


def eval_session(session, model, guard=None):
    counts = Counter()
    traces = []
    for sequence in session.sequences:
        dense = logits(model, sequence.signals)
        detected = list(events(dense, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP))
        veto = foreign_evidence(logits(guard, sequence.signals)) if guard is not None else None
        if veto is not None:
            selected = []
            for position, label, confidence in detected:
                center = position + DELAY
                if not veto_contact(veto, center):
                    selected.append((position, label, confidence))
                else:
                    counts["vetoed_events"] += 1
            detected = selected
        counts.update(score(sequence, detected))
        for cue, matches in assigned_contacts(sequence, detected):
            if cue.label == OTHER or cue.label in FOREIGN:
                counts["other_contacts"] += 1
                counts["other_triggered"] += int(bool(matches))
        traces.extend({"archive": session.capture, "session": session.ident, **row}
                      for row in beat_traces(sequence, dense, (*THREE, *FOREIGN), foreign=veto))
    return counts, traces


def evaluate(captures):
    cases = {archive: [encode_pairs(session, PAIR, split_foreign=True) for session in sessions]
             for archive, sessions in captures.items()}
    variants = (*SCHEMES, "joint_veto")
    totals = {scheme: Counter() for scheme in variants}
    dense = {scheme: [] for scheme in variants}
    details = {}
    for i, (archive, sessions) in enumerate(sorted(cases.items())):
        if len(sessions) < 2:
            continue
        training = [item for key, group in cases.items() if key != archive for item in group]
        adapt_at = first_labelled(sessions[0], 4, SCHEMES["two_foreign"])
        details[archive] = {scheme: [] for scheme in variants}
        trained = {}
        for scheme, labels in SCHEMES.items():
            historic = [collapse_foreign(s) for s in training] if scheme == "one_foreign" else training
            adapt_session = collapse_foreign(adapt_at) if scheme == "one_foreign" else adapt_at
            base = fit(historic, SEED + i, labels=labels)
            trained[scheme] = adapt(base, adapt_session, examples(historic, labels), SEED + i, top_layer=False, labels=labels)
        for scheme in variants:
            model = trained["pair_only"] if scheme == "joint_veto" else trained[scheme]
            guard = trained["one_foreign"] if scheme == "joint_veto" else None
            for session in sessions[1:]:
                stats, traces = eval_session(session, model, guard)
                dense[scheme].extend(traces)
                totals[scheme].update(stats)
                details[archive][scheme].append({"calibration_session": adapt_at.ident, "test_session": session.ident,
                                                "counts": stats})
            print(archive, scheme, dict(sum((x["counts"] for x in details[archive][scheme]), Counter())), flush=True)
    if not details:
        raise ValueError("Für den Vergleich fehlen unabhängige Kalibrierungs- und Testaufnahmen.")
    return {"protocol": "Same captures and target cues as the finger-pair benchmark. Models are fit on other archives "
                        "and adapt on four early examples of each applicable physical gesture or quiet. "
                        "Two non-target motions can share one output, or receive one output each.",
            "counts": totals, "archives": details,
            "clocked_replay": replay_dense({"dense_beats": dense}, extra_symbols=FOREIGN)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--export", type=Path)
    parser.add_argument("--scheme", choices=("one_foreign", "two_foreign"), default="two_foreign")
    args = parser.parse_args()
    torch.set_num_threads(2)
    captures = {}
    for path, doc, start, end in sorted(dossiers(args.beat, args.capture), key=lambda row: row[2]):
        try:
            session = prepare(path, doc, start, end)
        except signal.SignalError:
            continue
        captures.setdefault(session.capture, []).append(session)
    if len(captures) < 2:
        raise ValueError("Für den Fremdgestentest fehlen getrennte Rohmitschnitte.")
    if args.export:
        data = [encode_pairs(s, PAIR, split_foreign=True) for group in captures.values() for s in group]
        if args.scheme == "one_foreign":
            data = [collapse_foreign(s) for s in data]
        export(fit(data, SEED, labels=SCHEMES[args.scheme]), data, args.export)
        print(f"Exported {args.scheme}: {sum(len(s.sequences) for s in data)} aligned sequences.")
        return
    result = evaluate(captures)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
