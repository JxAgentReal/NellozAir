"""Benchmark personal templates on later held-out sEMG rounds."""

import argparse
from collections import Counter
import json
from pathlib import Path

from . import signal
from .pocket_calibration import first_labelled
from .pocket_continuous import dossiers
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP
from .pocket_events import beat_traces, events, prepare, score
from .pocket_templates import ContactTemplates


def evaluate(captures):
    total, traces, rounds = {}, {}, {}
    for count in (4, 8, 12):
        tag = f"template_{count}"
        total[tag], traces[tag], rounds[tag] = Counter(), [], []
        for archive, sessions in sorted(captures.items()):
            if len(sessions) < 2:
                continue
            calibration = first_labelled(sessions[0], count)
            model = ContactTemplates.fit(calibration.sequences)
            for session in sessions[1:]:
                stats = Counter()
                for sequence in session.sequences:
                    probabilities = model.probabilities(sequence.signals)
                    detected = list(events(probabilities, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP))
                    stats.update(score(sequence, detected))
                    traces[tag].extend({"archive": archive, "session": session.ident, **row}
                                       for row in beat_traces(sequence, probabilities))
                total[tag].update(stats)
                rounds[tag].append({"archive": archive, "session": session.ident, "counts": stats})
                print(tag, session.ident, stats["correct"], flush=True)
    if not any(rounds.values()):
        raise ValueError("Für die Prüfung fehlen frühere Kalibrierung und spätere Zielrunden.")
    return {"protocol": "Only labelled examples from the earliest complete round in each capture fit the templates. "
                        "Later rounds score hard events and provide dense probability traces.",
            "scores": total, "sessions": rounds, "dense_beats": traces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    captures = {}
    for path, doc, start, end in sorted(dossiers(args.beat, args.capture), key=lambda row: row[2]):
        try:
            session = prepare(path, doc, start, end)
        except signal.SignalError:
            continue
        captures.setdefault(session.capture, []).append(session)
    payload = evaluate(captures)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
