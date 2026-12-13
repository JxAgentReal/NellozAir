"""Check phrase-level corroboration for the one-finger Sprint models."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from . import pocket_code, pocket_one_finger as single, pocket_rhythm as rhythm
from .pocket_clocked import STEP_MS
from .pocket_event_signal import EventWeights
from .pocket_index_only_bench import CANDIDATES
from .pocket_one_finger_bench import TRIALS, extract, sample_beats
from .pocket_wrist_bench import MODEL_NAMES, SECTIONS, from_event_weights, wrist_recordings


FILES = {"primary": MODEL_NAMES["personal"], "wrist": CANDIDATES["binary_with_wrist_control"]}
INTERVAL = rhythm.TEXT_INTERVAL_MS


def decide(primary, support):
    proposed = single.decode(primary)
    exact = single.decode(primary, exact=True)
    confirmed_loose = single.confirm(proposed, support, threshold=.30)
    confirmed_strict = single.confirm(proposed, support)
    return {
        "personal_exact": exact,
        "personal_correct_one": proposed,
        "confirm_two_at_30": confirmed_loose,
        "confirm_two_at_50": confirmed_strict,
        "confirm_repairs_at_50": np.where(exact >= 0, exact, confirmed_strict),
    }


def device_replay(root):
    models = {name: EventWeights(root / path) for name, path in FILES.items()}
    notebook = json.loads((root / "benchmark-live-meta-calibration.json").read_text(encoding="utf-8"))
    fit_ids = {row["id"] for row in notebook["calibration"]}
    selected_ids = {row["id"] for row in notebook["validation"][notebook["selected"]].values()}
    database = (root / "pocket.sqlite3").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,interval,start_ms,raw FROM rhythm_trials "
                          "WHERE pattern='index' AND posture='frei' AND raw IS NOT NULL AND report IS NOT NULL "
                          "ORDER BY start_ms,id").fetchall()
    lengths = np.asarray([len(pocket_code.words(entry["text"])) for entry in single.catalog("de")])
    results = []
    for row in rows:
        if row[0] in fit_ids:
            continue
        references = np.random.default_rng(1408).integers(len(lengths), size=TRIALS)
        codes = np.asarray(single.CODES)[references]
        estimated = []
        for model in models.values():
            _, _, presses, rests = extract(row, model, phase_override=rhythm.TARGET_TAP_OFFSET_MS)
            rng = np.random.default_rng(6061)
            radius = round(INTERVAL * .35 / STEP_MS)
            estimated.append(sample_beats(presses, rests, codes, rng, radius, 45))
        outputs = {}
        for name, values in decide(*estimated).items():
            matches = values == references
            outputs[name] = {"correct": int(matches.sum()), "wrong": int(((values >= 0) & ~matches).sum()),
                             "rejected": int((values < 0).sum()),
                             "simulated_correct_text_wpm": float(lengths[references[matches]].sum() * 60000 /
                                                                  (TRIALS * INTERVAL * single.BEATS))}
        results.append({"id": row[0], "role": "model_selection" if row[0] in selected_ids else "later_round",
                        "results": outputs})
    return results


def movement_replay(root, source):
    people = json.loads((source / "fetch-summary.json").read_text(encoding="utf-8"))["completed"]
    models = {name: from_event_weights(root / path) for name, path in FILES.items()}
    measurements = {}
    for channel_map in (0, 1):
        individual = {}
        totals = defaultdict(lambda: [{"blocks": 0, "phrases": 0} for _ in range(4)])
        for person in people:
            trials = []
            for label, (_, recording) in wrist_recordings(source / person, models, channel_map).items():
                group = "neutral" if label == SECTIONS[0] else "motion"
                start = 1000.
                length = len(recording["primary"].scores) * STEP_MS
                for phase, offset in enumerate(np.arange(4) * INTERVAL / 4):
                    count = int((length - start - offset) // (INTERVAL * single.BEATS))
                    if count <= 0:
                        continue
                    stamps = start + offset + np.arange(count * single.BEATS) * INTERVAL
                    observed = [rhythm.contact_windows(stamps, item.scores, 0)[..., 0].max(axis=1).reshape(-1, single.BEATS)
                                for item in recording.values()]
                    outputs = {name: int((values >= 0).sum()) for name, values in decide(*observed).items()}
                    trials.append({"stage": label, "phase_ms": float(offset), "blocks": count, "phrase_outputs": outputs})
                    for mode, value in outputs.items():
                        totals[(group, mode)][phase]["blocks"] += count
                        totals[(group, mode)][phase]["phrases"] += value
            individual[person] = trials
            print("new held-out movement", person, "channel subset", channel_map, flush=True)
        grouped = {}
        for (group, mode), counts in totals.items():
            grouped.setdefault(group, {})[mode] = counts
        measurements[str(channel_map)] = {"totals": grouped, "people": individual}
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--wrist-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        report = {"device_replayed_phrases": device_replay(args.root),
                  "continuous_unrelated_wrist_motion": movement_replay(args.root, args.wrist_source),
                  "weights_sha256": {name: hashlib.sha256((args.root / path).read_bytes()).hexdigest()
                                     for name, path in FILES.items()},
                  "simulations_per_device_recording": TRIALS,
                  "protocol": "Same time windows and random draws for both models. Personal model proposes every "
                              "phrase. The second model can confirm two of the three expected contacts at fixed "
                              "thresholds of 0.30 or 0.50. The strict repair option protects only corrected phrases "
                              "while all exact phrases still pass. Device tests recombine measured isolated contacts "
                              "with up to 45 ms artificial jitter. Uninterrupted external wrist motion uses eight "
                              "previously unused people and four separate clock phases; no participant was used to "
                              "tune these acceptance settings. No physical pocket trial was available."}
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
