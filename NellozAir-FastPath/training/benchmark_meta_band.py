"""Probe domain transfer on the existing, person-specific FastPath fist recordings."""

import argparse
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfilt
import torch

from benchmark_meta_pose import decode_causal, expand_electrodes, load_reference


LABELS = ("rest", "fist", "open")
BAND_RATE = 2048
REPLAY_RATE = 2000
CUE_PREROLL_MS = 1400
REPLAY_SAMPLES = 5120


def recordings(rounds, split, raw):
    examples = []
    for role, names in (("train", split["training_rounds"]), ("test", split["test_rounds"])):
        for name in names:
            doc = json.loads((rounds / (name + ".json")).read_text(encoding="utf-8"))
            if doc["mode"] != "beat":
                raise ValueError(f"{name} requires its own transition timing")
            for row in doc["trials"]:
                if row["label"] in LABELS:
                    examples.append((role, name, LABELS.index(row["label"]), row["ms"] - 450))
    if {r[1] for r in examples if r[0] == "train"} & {r[1] for r in examples if r[0] == "test"}:
        raise ValueError("A local round cannot be used for both calibration and blind testing")
    earliest = min(cue for *_, cue in examples) - CUE_PREROLL_MS - 1600
    latest = max(cue for *_, cue in examples) + 2300
    captures = []
    for path in sorted(raw.glob("*.samples.jsonl")):
        if not path.stat().st_size:
            continue
        frames = []
        with path.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                stamp = row["host_received_unix_ms"]
                if earliest <= stamp <= latest:
                    frames.append((row["sequence"], row["band_timestamp_us"], stamp, row["samples"]))
        if frames:
            captures.append((frames, [row[2] for row in frames]))
    return examples, captures


def recorded_signal(captures, at, slice_capture):
    for frames, clocks in captures:
        if not clocks[0] <= at <= clocks[-1]:
            continue
        left = bisect_left(clocks, at - 1510)
        right = bisect_left(clocks, at + 2800)
        try:
            return np.asarray(slice_capture(frames[left:right], at, REPLAY_SAMPLES), dtype=np.float32)
        except ValueError:
            continue
    return None


def band_signal(samples):
    coefficients = butter(2, 20, fs=BAND_RATE, btype="highpass", output="sos").astype(np.float32)
    emg = sosfilt(coefficients, samples - samples[0], axis=0)
    ticks = np.arange((len(emg) - 1) * REPLAY_RATE // BAND_RATE + 1) * BAND_RATE
    left, remainder = np.divmod(ticks, REPLAY_RATE)
    right = np.minimum(left + 1, len(emg) - 1)
    fraction = remainder[:, None].astype(np.float32) / REPLAY_RATE
    return emg[left] * (1 - fraction) + emg[right] * fraction


def learned_projection(x, y, train):
    mean = x[train].mean(axis=0)
    scale = np.maximum(x[train].std(axis=0), 1e-5)
    normalized = (x - mean) / scale
    fit = np.column_stack((normalized, np.ones(len(x))))
    inputs = fit[train]
    target = np.eye(len(LABELS))[y[train]]
    weights = np.linalg.solve(inputs.T @ inputs + .08 * len(inputs) * np.eye(inputs.shape[1]), inputs.T @ target)
    return (fit @ weights).argmax(axis=1)


def round_validation(x, y, train, rounds):
    correctly = 0
    for role in np.unique(rounds[train]):
        check = train & (rounds == role)
        predicted = learned_projection(x, y, train & ~check)
        correctly += int((predicted[check] == y[check]).sum())
    return correctly


def measure(model, signals, scale, rotation):
    result = []
    onset = CUE_PREROLL_MS * REPLAY_RATE // 1000 - model.left_context
    start = onset + 380 * REPLAY_RATE // 1000
    end = onset + 1020 * REPLAY_RATE // 1000
    for start_batch in range(0, len(signals), 12):
        x = signals[start_batch:start_batch + 12]
        x = expand_electrodes(np.roll(x, rotation, axis=-1) * np.float32(scale))
        pose = decode_causal(model, x)[:, start:end]
        result.append(np.concatenate((pose.mean(axis=1), pose.std(axis=1)), axis=1))
    return np.concatenate(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("rounds", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("studio", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.studio.resolve()))
    from studio_semg import BandCapture

    torch.set_num_threads(3)
    model = load_reference(args.teacher)
    protocol = json.loads(args.split.read_text(encoding="utf-8"))
    examples, captures = recordings(args.rounds, protocol, args.raw)
    kept, decoded, omitted = [], [], Counter()
    for role, round_id, label, cue in examples:
        data = recorded_signal(captures, cue - CUE_PREROLL_MS, BandCapture.slice)
        if data is None:
            omitted[role] += 1
            continue
        kept.append((role, round_id, label))
        decoded.append(band_signal(data))
    print(f"{len(kept)} vollständige echte Bandaufnahmen. Paketlücken: {dict(omitted)}", flush=True)
    if not kept:
        raise ValueError("No matching contiguous captures")
    signals = np.stack(decoded)
    train = np.array([role == "train" for role, _, _ in kept])
    rounds = np.array([name for _, name, _ in kept])
    y = np.array([label for _, _, label in kept])
    lo, hi = [round((CUE_PREROLL_MS + delay) * REPLAY_RATE / 1000) for delay in (380, 1020)]
    envelope = np.log(np.sqrt(np.mean(signals[:, lo:hi] ** 2, axis=1)).clip(min=.001))
    candidates = []
    train_signals = signals[train]
    for scale in (.08, .20, .40):
        for rotation in (0, 2):
            estimates = measure(model, train_signals, scale, rotation)
            valid = np.ones(train.sum(), dtype=bool)
            merit = round_validation(estimates, y[train], valid, rounds[train])
            candidates.append((merit, scale, rotation))
            print(f"Kalibrierung {scale:g}, Kanaldrehung {rotation}: {merit}/{train.sum()}", flush=True)
    _, scale, rotation = max(candidates, key=lambda item: item[0])
    angles = measure(model, signals, scale, rotation)
    report = {"usable_train_trials": int(train.sum()), "usable_test_trials": int((~train).sum()),
              "excluded_packet_gaps": dict(omitted), "selected_input_scale": scale,
              "selected_channel_rotation": rotation, "models": {},
              "limitations": "Unknown hardware voltage scale and electrode order. Only rest, closed and open hand are labeled."}
    for mode, x in (("emg_envelope", envelope), ("meta_joint_angles", angles),
                    ("joint_angles_and_envelope", np.concatenate((angles, envelope), axis=1))):
        prediction = learned_projection(x, y, train)
        test = ~train
        counts = {label: {guess: int(((y == i) & (prediction == j) & test).sum())
                          for j, guess in enumerate(LABELS)} for i, label in enumerate(LABELS)}
        correct = int((prediction[test] == y[test]).sum())
        print(mode, f"{correct}/{test.sum()}", flush=True)
        report["models"][mode] = {"correct": correct, "matrix": counts}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
