"""Compare two classifiers on the exact same prefix-only, subject-held-out inputs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from benchmark_meta_pose import CHECKSUM, FINGER_BIN, roster
from gesture_replay_metrics import GestureEventMetrics
from train_hand_generalized import macro_ap, results
from train_meta_gesture_head import GestureHead, probabilities
from nelloz.hand_pose import POSES


def load_head(path):
    head = GestureHead().eval()
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive["poses"]) != POSES:
            raise ValueError(f"{path.name} uses a different gesture list")
        limits = archive["thresholds"].copy()
        head.load_state_dict({k: torch.from_numpy(archive[k].copy()) for k in head.state_dict()})
    return head, limits


def aggregate(records, limits):
    labels = np.concatenate([r[0] for r in records])
    predictions = [np.concatenate(part) for part in zip(*(r[1] for r in records))]
    return [results(scores, labels, threshold) for scores, threshold in zip(predictions, limits)]


def compare(prepared, people, baseline, candidate):
    models, limits = zip(load_head(baseline), load_head(candidate))
    replay = GestureEventMetrics(*limits)
    each = defaultdict(list)
    excluded = 0
    for path in sorted(prepared.glob("*.npz")):
        person = path.stem.split("--")[1]
        if person not in people:
            continue
        with np.load(path, allow_pickle=False) as pack:
            windows = torch.from_numpy(pack["angles"])
            labels, frames = pack["truth"], pack["frame"] // FINGER_BIN
        if not len(windows):
            excluded += 1
            continue
        predictions = [probabilities(model, windows) for model in models]
        replay.update(frames, labels, *predictions)
        each[person].append((labels, predictions))
    if set(each) != people:
        raise ValueError(f"Missing test recordings for {sorted(people - each.keys())}")
    pooled = aggregate([row for rows in each.values() for row in rows], limits)
    individual = {person: [macro_ap(row) for row in aggregate(records, limits)]
                  for person, records in each.items()}
    event_summary = replay.report()
    names = ("prior", "candidate")
    models = {}
    for i, name in enumerate(names):
        events = event_summary[name]
        models[name] = {"macro_ap": macro_ap(pooled[i]), "per_pose": pooled[i],
                        "event_totals": {metric: sum(g[metric] for g in events.values())
                                         for metric in ("hit", "false", "missed")},
                        "mean_subject_ap": float(np.mean([row[i] for row in individual.values()]))}
    return {"people": len(each), "recordings": replay.recordings, "excluded_recordings": excluded,
            "frames": replay.frames, "prefix_only_inputs": True, "models": models,
            "subject_ap": individual, "event_replay": event_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prefix = args.teacher / ("causal-windows-" + CHECKSUM[:12])
    recordings = {p.stem for p in args.recordings.glob("*.bdf")}
    if not recordings or recordings != {p.stem for p in prefix.glob("*.npz")}:
        raise ValueError("The prefix-only feature cache must cover every local raw recording")
    torch.set_num_threads(3)
    report = compare(prefix, roster(args.archive), args.teacher / "gesture-head.npz",
                     args.teacher / "causal-gesture-head.npz")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: row["macro_ap"] for name, row in report["models"].items()}, flush=True)


if __name__ == "__main__":
    main()
