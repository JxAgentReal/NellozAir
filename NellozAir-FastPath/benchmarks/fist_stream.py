"""Replay held-out Nelloz studio recordings through streaming pose inference."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.fist import ClipboardGestures, MuscleFeatures, POSES, load_fist_profile


class ClipboardProbe:
    """Keep clipboard writes virtual while exercising the real action gate."""

    def __init__(self):
        self.sequence = 0

    def copy_selected(self):
        self.sequence += 1
        return self.sequence

    def copy_result(self, ticket):
        return ticket

    def paste_clipboard(self, sequence):
        return sequence == self.sequence


def signals(folder, start, end):
    streams = []
    for path in folder.glob("*.samples.jsonl"):
        frames = []
        with path.open("rb") as file:
            for line in file:
                if not line.endswith(b"\n"):
                    break
                frame = json.loads(line)
                stamp = frame["host_received_unix_ms"]
                if start <= stamp <= end:
                    frames.append((stamp, {"sequence": frame["sequence"],
                                           "values": sum(frame["samples"], [])}))
        if frames:
            streams.append(frames)
    return sorted(streams, key=lambda group: group[0][0])


def replay(profile, folder, trials, mode):
    offset = 820 if mode == "transition" else 450
    period = 1900 if mode == "transition" else 1500
    cues = [row["ms"] - offset for row in trials]
    outcome = [[False, False] for _ in trials]
    computation, delays = [], []
    actions = {"copied": [0, 0], "pasted": [0, 0]}
    archives = signals(folder, cues[0] - 1000, cues[-1] + period)
    for frames in archives:
        source = profile.extractor() if hasattr(profile, "extractor") else MuscleFeatures()
        candidate = stable = None
        repeats = 0
        previous = None
        for stamp, event in frames:
            if previous is not None and event["sequence"] != previous + 1:
                candidate = stable = None
                repeats = 0
            previous = event["sequence"]
            start = time.perf_counter_ns()
            feature = source.feed(event)
            if feature is None:
                continue
            pose = profile.classify(feature)
            computation.append((time.perf_counter_ns() - start) / 1e6)
            if pose == candidate:
                repeats += 1
            else:
                candidate, repeats = pose, 1
            if pose is None or repeats < 3:
                continue
            i = bisect_right(cues, stamp) - 1
            if i < 0:
                continue
            elapsed = stamp - cues[i]
            row = trials[i]
            # Early transition carry-over does not count as a hit. It does
            # count as a wrong trigger if a new gesture actually stabilized.
            if 200 <= elapsed <= period and pose == row["label"]:
                if not outcome[i][0] and pose in ("fist", "open"):
                    delays.append(elapsed)
                outcome[i][0] = True
            if pose != stable and pose in ("fist", "open") and pose != row["label"]:
                outcome[i][1] = True
            stable = pose

    for frames in archives:
        gate = ClipboardGestures(ClipboardProbe(), profile)
        desired = {"copied": "fist", "pasted": "open"}
        for stamp, event in frames:
            action = gate.feed(event, stamp / 1000)
            if action in actions:
                i = bisect_right(cues, stamp) - 1
                valid = i >= 0 and trials[i]["label"] == desired[action] and stamp <= cues[i] + period
                actions[action][not valid] += 1

    metrics = {label: [0, 0, 0] for label in POSES} | {"other": [0, 0, 0]}
    for trial, (hit, false) in zip(trials, outcome):
        label = trial["label"] if trial["label"] in POSES else "other"
        counts = metrics[label]
        counts[0] += hit if label != "other" else not false
        counts[1] += 1
        counts[2] += false
    return metrics, computation, delays, actions


def percentiles(values):
    if not values:
        return {}
    return {f"p{p}": round(float(np.percentile(values, p)), 3) for p in (50, 95, 99)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("split_report", type=Path)
    parser.add_argument("rounds", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    model = load_fist_profile(args.model)
    report = json.loads(args.split_report.read_text(encoding="utf-8"))
    rounds = {}
    clipboard_actions = {}
    times, delays = [], []
    for ident in report["test_rounds"]:
        payload = json.loads((args.rounds / (ident + ".json")).read_text(encoding="utf-8"))
        outcomes, processing, response, actions = replay(model, args.raw, payload["trials"], payload["mode"])
        rounds[ident] = outcomes
        clipboard_actions[ident] = actions
        times.extend(processing)
        delays.extend(response)
    if not times:
        raise ValueError("No matching live archive frames")
    totals = {pose: [sum(r[pose][i] for r in rounds.values()) for i in range(3)]
              for pose in (*POSES, "other")}
    result = {"total": totals, "rounds": rounds, "processing_ms": percentiles(times),
              "cue_to_pose_ms": percentiles(delays), "processing_count": len(times),
              "clipboard_simulation_correct_and_wrong": {
                  action: [sum(r[action][i] for r in clipboard_actions.values()) for i in range(2)]
                  for action in ("copied", "pasted")}}
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
