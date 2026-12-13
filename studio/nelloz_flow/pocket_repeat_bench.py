"""Reproduce the two-finger refractory comparison on the personal raw captures."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np

from . import pocket_rhythm as rhythm, signal
from .pocket_event_signal import EventWeights, contact_gaps


PROFILES = ("direct_meta_personal_125ms", "direct_meta_personal_switch", "direct_meta_personal")
FIELDS = ("correct", "wrong", "missed", "extra")


def evaluate(root):
    calibration = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    held = {row["id"] for row in calibration["validation"][calibration["selected"]].values()}
    training = {row["id"] for row in calibration["calibration"]}
    model = EventWeights(root / "pocket-direct-meta-personal-sprint.npz")
    models = dict.fromkeys(PROFILES, model)
    total = {subset: {name: Counter() for name in PROFILES} for subset in ("held", "calibration")}
    trials = []
    with closing(sqlite3.connect((root / "pocket.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,pattern,posture,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE raw IS NOT NULL AND report IS NOT NULL ORDER BY start_ms").fetchall()
    for ident, pattern, posture, interval, start, raw in rows:
        if ident not in held and ident not in training:
            continue
        expected, _ = rhythm.plan(pattern)
        span = signal.Span(start - rhythm.LEAD_MS, np.frombuffer(raw, dtype="<u2").reshape(-1, 8))
        outputs = rhythm.analyze(span, start, interval, expected, models)
        subset = "held" if ident in held else "calibration"
        counts = {name: {key: result[key] for key in FIELDS} for name, result in outputs.items()}
        for name, values in counts.items():
            total[subset][name].update(values)
        trials.append({"id": ident, "role": subset, "pattern": pattern, "posture": posture,
                       "interval_ms": interval, "counts": counts})
    if len(trials) != len(held | training):
        raise ValueError("Für dieses Replay fehlen Rohdaten aus der persönlichen Kalibrierung.")
    return {"protocol": "Same real rhythm captures and same personal weights, using the studio inference path. "
                        "The held rounds were previously used to choose the personal model. "
                        "The cue sequences tested each finger separately at 400 ms.",
            "gap_blocks": {name: contact_gaps(name) for name in PROFILES}, "counts": total, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    print(json.dumps(result["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
