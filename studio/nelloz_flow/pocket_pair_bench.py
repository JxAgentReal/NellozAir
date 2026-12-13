"""Compare all two-finger vocabularies on identical historical capture splits."""

import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import torch

from . import signal
from .pocket_bench import SEED
from .pocket_calibration import adapt, examples, first_labelled
from .pocket_continuous import dossiers
from .pocket_dense_bench import evaluate as replay_dense
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP
from .pocket_events import OTHER, assigned_contacts, beat_traces, encode_pairs, events, export, fit, logits, prepare, score
from .pocket_signal import LOCAL


PAIRS = tuple(combinations(LOCAL[1:], 2))


def score_session(fitted, session, *, export_traces=False):
    counts = Counter()
    traces = []
    for sequence in session.sequences:
        probabilities = logits(fitted, sequence.signals)
        detected = list(events(probabilities, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP))
        counts.update(score(sequence, detected))
        for cue, matches in assigned_contacts(sequence, detected):
            if cue.label == OTHER:
                counts["other_contacts"] += 1
                counts["other_triggered"] += int(bool(matches))
        if export_traces:
            traces.extend({"archive": session.capture, "session": session.ident, **row}
                          for row in beat_traces(sequence, probabilities))
    return counts, traces


def evaluate(captures):
    comparisons, traces = {}, {}
    for pair in PAIRS:
        name = "-".join(pair)
        recoded = {archive: [encode_pairs(session, pair) for session in sessions] for archive, sessions in captures.items()}
        totals = {mode: Counter() for mode in ("base", "adapted")}
        detail = []
        dense = []
        for i, (archive, sessions) in enumerate(sorted(recoded.items())):
            if len(sessions) < 2:
                continue
            training = [item for key, group in recoded.items() if key != archive for item in group]
            local = first_labelled(sessions[0], 4)
            fitted = fit(training, SEED + i)
            adapted = adapt(fitted, local, examples(training), SEED + i, top_layer=False)
            for session in sessions[1:]:
                base_scores, _ = score_session(fitted, session)
                tuned_scores, sample = score_session(adapted, session, export_traces=True)
                dense.extend(sample)
                totals["base"].update(base_scores)
                totals["adapted"].update(tuned_scores)
                detail.append({"archive": archive, "calibration_session": local.ident, "test_session": session.ident,
                               "base": base_scores, "adapted": tuned_scores})
        if not detail:
            raise ValueError("Für den Paarvergleich fehlen getrennte Kalibrierungs- und Testaufnahmen.")
        comparisons[name] = {"fingers": pair, "counts": totals, "sessions": detail}
        traces[name] = dense
        print(name, dict(totals["adapted"]), flush=True)
    return {"protocol": "Same continuous retail captures and cut alignment across six pairs. "
                        "A local causal model is trained on other archives; four early examples per class from the "
                        "held archive fit the calibrated head. Later whole rounds are scored.",
            "comparisons": comparisons, "clocked_replay": replay_dense({"dense_beats": traces})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path)
    action.add_argument("--export-index-ring", type=Path)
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
        raise ValueError("Für den Paarvergleich fehlen getrennte Rohmitschnitte.")
    if args.export_index_ring:
        recoded = [encode_pairs(session, ("index", "ring")) for sessions in captures.values() for session in sessions]
        export(fit(recoded, SEED), recoded, args.export_index_ring)
        print(f"Exported index/ring model: {sum(len(s.sequences) for s in recoded)} aligned sequences.")
        return
    result = evaluate(captures)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
