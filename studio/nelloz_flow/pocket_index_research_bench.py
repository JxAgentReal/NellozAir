"""Verify index-detector corroboration on continuous, labelled Meta research recordings."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import signal
from threadpoolctl import threadpool_limits
import torch

from .pocket_event_signal import DELAY
from .pocket_index_fusion_bench import FILES
from .pocket_public import matches
from .pocket_wrist_bench import STEP_MS, from_event_weights, proposals


SOURCE_RATE = 2000
OUTPUT_RATE = 2048
SECS_PER_HOLD = 24
TIMESTAMP_TOLERANCE = .175


def verified_files(root, corpus):
    status = {}
    with corpus.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            status.setdefault(Path(row["dataset"]).name, set()).add(row["split"])
    return [path for path in sorted(root.glob("discrete_gestures*.hdf5")) if status.get(path.name) == {"test"}]


def filter_contacts(observed, secondary, lower, upper):
    filtered = {name: [] for name in ("personal", "personal_confirm_30", "personal_confirm_50")}
    for event in observed.contacts:
        if event.label != "index" or not lower <= event.time_ms < upper:
            continue
        filtered["personal"].append(event.time_ms / 1000)
        row = round(event.time_ms / STEP_MS) + DELAY
        score = secondary.scores[max(0, row - 4):row + 1, 0].max()
        if score >= .30:
            filtered["personal_confirm_30"].append(event.time_ms / 1000)
        if score >= .50:
            filtered["personal_confirm_50"].append(event.time_ms / 1000)
    return filtered


def measure_stage(stage, pos, emg, clock, model):
    first, last = clock.searchsorted((stage.start, min(stage.end, stage.start + SECS_PER_HOLD + 2.)))
    times = clock[first:last]
    if len(times) < SOURCE_RATE * 4 or float((times[-1] - times[0]) / (len(times) - 1)) < .00049:
        return None
    expected = times[0] + np.arange(len(times)) / SOURCE_RATE
    if np.max(abs(times - expected)) > .024:
        return None
    unit = signal.resample_poly(emg[first:last][:, ::2], 128, 125, axis=0)
    neutral = unit[:OUTPUT_RATE]
    primary = proposals(unit, neutral, model["primary"])
    support = proposals(unit, neutral, model["wrist"])
    measurements = filter_contacts(primary, support, 1900, (len(unit) / OUTPUT_RATE * 1000) - 350)
    expected_time = pos[pos.ge(times[0] + 1.8) & pos.lt(times[-1] - .45)]
    intended = np.sort(expected_time.to_numpy() - times[0] + .10)
    return {name: {"target": len(intended), "detected": len(out),
                   "matched": matches(intended, out, max_error=TIMESTAMP_TOLERANCE)}
            for name, out in measurements.items()}


def evaluate(root, research, corpus):
    models = {name: from_event_weights(root / filename) for name, filename in FILES.items()}
    all_results = {}
    totals = {}
    paths = verified_files(research, corpus)
    if not paths:
        raise ValueError("Keine offiziellen kontinuierlichen Testaufnahmen gefunden.")
    for path in paths:
        stages = pd.read_hdf(path, "stages")
        stages = stages[stages["name"].str.startswith("pinch_release_static_")]
        labels = pd.read_hdf(path, "prompts")
        index_press = labels.loc[labels["name"] == "index_press", "time"]
        rows = []
        with h5py.File(path) as file:
            raw = file["data"]
            times = raw.fields("time")[:]
            for stage in stages.itertuples():
                results = measure_stage(stage, index_press, raw.fields("emg"), times, models)
                if results is None:
                    continue
                rows.append({"task": stage.name, "counts": results})
                for name, count in results.items():
                    totals.setdefault(name, Counter()).update(count)
        all_results[path.stem] = {"evaluated_stages": rows, "skipped_stages": len(stages) - len(rows)}
        print(path.name, "static stages tested", len(rows), flush=True)
    if not totals:
        raise ValueError("In diesen Dateien fehlen ausreichend gleichmäßige Testabschnitte.")
    for row in totals.values():
        row["precision"] = row["matched"] / max(1, row["detected"])
        row["recall"] = row["matched"] / max(1, row["target"])
    return {"results": totals, "recordings": all_results,
            "protocol": "Native FRL Discrete Gestures research-band test participants, first recorded static "
                        "finger-task segments per person; the onsets are the published cue timestamps plus 100 ms. "
                        "One-to-one matching within 175 ms. Eight alternating physical channels at 2000 Hz are "
                        "resampled to 2048 Hz. The first second initializes the envelope on each segment and remains "
                        "outside scoring. A corroboration can only remove an already proposed index event. "
                        "The research band and intended task differ from open writing with the retail band."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--research", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        data = evaluate(args.root, args.research, args.corpus)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    print(data["results"])
