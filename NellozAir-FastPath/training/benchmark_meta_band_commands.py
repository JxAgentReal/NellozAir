"""Compare unintended advanced commands on held-out recordings from the real band."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from benchmark_meta_band import CUE_PREROLL_MS, LABELS, REPLAY_RATE, band_signal, recorded_signal, recordings
from benchmark_meta_pose import FINGER_BIN, decode_causal, expand_electrodes, load_reference
from compare_meta_gesture_heads import load_head
from gesture_replay_metrics import simulated_commands
from train_meta_gesture_head import CONTEXT, probabilities


SESSION_WINDOW = (250, 1100)


def band_windows(model, recordings, scale, rotation):
    for start in range(0, len(recordings), 12):
        batch = recordings[start:start + 12]
        emg = np.stack([waves for _, waves in batch])
        channels = expand_electrodes(np.roll(emg, rotation, axis=-1) * np.float32(scale))
        estimated = decode_causal(model, channels)
        bins = estimated.shape[1] // FINGER_BIN
        poses = np.median(estimated[:, :bins * FINGER_BIN].reshape(len(batch), bins, FINGER_BIN, 20), axis=2)
        offset = model.left_context * 1000 / REPLAY_RATE - CUE_PREROLL_MS
        elapsed = np.arange(CONTEXT, bins + 1) * (FINGER_BIN * 1000 / REPLAY_RATE) + offset
        selected = np.flatnonzero((elapsed >= SESSION_WINDOW[0]) & (elapsed <= SESSION_WINDOW[1]))
        for (pose, _), angles in zip(batch, poses, strict=True):
            windows = np.lib.stride_tricks.sliding_window_view(angles, CONTEXT, axis=0).transpose(0, 2, 1)
            yield pose, selected, torch.from_numpy(windows[selected].copy())


def replay(teacher, rounds, protocol, raw, calibration, models, slice_capture):
    held_out = {"training_rounds": [], "test_rounds": protocol["test_rounds"]}
    examples, captures = recordings(rounds, held_out, raw)
    segments = []
    for _, _, label, cue in examples:
        raw_signal = recorded_signal(captures, cue - CUE_PREROLL_MS, slice_capture)
        if raw_signal is not None:
            segments.append((label, band_signal(raw_signal)))
    if not segments:
        raise ValueError("The held-out rounds do not match any contiguous band signals")
    counters = {name: Counter() for name in models}
    quiet = dict.fromkeys(models, 0)
    by_label = {name: {gesture: Counter() for gesture in LABELS} for name in models}
    for gesture, frames, angles in band_windows(
            teacher, segments, calibration["selected_input_scale"], calibration["selected_channel_rotation"]):
        for name, (head, limits) in models.items():
            commands = simulated_commands(frames, probabilities(head, angles), limits)
            counters[name].update(commands)
            by_label[name][LABELS[gesture]].update(commands)
            quiet[name] += int(not commands)
    return {"held_out_recordings": len(segments), "excluded_for_incomplete_signal": len(examples) - len(segments),
            "cue_interval_ms": SESSION_WINDOW, "simulated_unrelated_commands": counters,
            "recordings_without_simulated_command": quiet, "commands_by_prompted_pose": by_label,
            "context": "Held-out trials were rest, open hand, and closed hand. The replay has no hardware contact or IMU signals."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("rounds", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("studio", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.studio.resolve()))
    from studio_semg import BandCapture

    torch.set_num_threads(3)
    teacher = load_reference(args.teacher)
    models = {"prior": load_head(args.teacher / "gesture-head.npz"), "candidate": load_head(args.candidate)}
    split = json.loads(args.split.read_text(encoding="utf-8"))
    calibration = json.loads((args.teacher / "meta-real-band.json").read_text(encoding="utf-8"))
    report = replay(teacher, args.rounds, split, args.raw, calibration, models, BandCapture.slice)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({"recordings": report["held_out_recordings"], **report["simulated_unrelated_commands"]}, flush=True)


if __name__ == "__main__":
    main()
