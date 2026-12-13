"""Replay labelled historical Beat bouts with leave-whole-capture-out training."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import signal as scipy_signal
import torch

from . import morse, signal
from .pocket_bench import SEED, THREE, local_trials, predict_tcn, train_tcn
from .pocket_peak import PeakGate
from .pocket_signal import fit_window, temporal_features


def key(line):
    return json.loads(line)["host_received_unix_ms"]


def size_range(path):
    with path.open("rb") as f:
        first = key(f.readline())
        f.seek(max(0, path.stat().st_size - 8192))
        last = key(f.read().splitlines()[-1])
        return first, last


def scan(path, lower, upper):
    with path.open("rb") as file:
        lo, hi = 0, path.stat().st_size
        while hi - lo > 32000:
            middle = (lo + hi) // 2
            file.seek(middle)
            file.readline()
            line = file.readline()
            if not line.strip() or key(line) > lower:
                hi = middle
            else:
                lo = middle
        file.seek(lo)
        if lo:
            file.readline()
        for line in file:
            if not line.endswith(b"\n"):
                break
            record = json.loads(line)
            stamp = record["host_received_unix_ms"]
            if stamp >= upper:
                break
            if stamp >= lower:
                yield record["sequence"], record["band_timestamp_us"], stamp, record["samples"]


def dossiers(beat, capture):
    archives = []
    for path in capture.glob("nelloz-capture-*.samples.jsonl"):
        if path.stat().st_size < 16000:
            continue
        try:
            start, end = size_range(path)
        except (ValueError, KeyError, OSError):
            continue
        archives.append((start, end, path))
    for path in sorted(beat.glob("*.session.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        start = min(t["start_ms"] for t in doc["trials"])
        end = max(t["start_ms"] for t in doc["trials"])
        hit = next((archive for left, right, archive in archives if left <= start - 1300 and right >= end + 1000), None)
        if hit:
            yield hit, doc, start, end


def gated_events(frames, quiet, start, fitted):
    gate = morse.ContactGate(quiet, fit_window)
    emitted = []
    pending = []
    previous = None
    for seq, clock, arrival, samples in frames:
        if previous is not None and seq != previous + 1:
            gate.clear()
            pending.clear()
        previous = seq
        if arrival < start - 180:
            continue
        pending.extend(samples)
        if len(pending) == signal.HOP:
            gate_was_active = bool(gate.segment)
            activations = gate.push(np.asarray(pending, dtype=np.uint16))
            pending.clear()
            if gate.segment and not gate_was_active:
                offset_us = guess_clock_offset(frames, arrival, clock)
                onset = clock / 1000 + offset_us / 1000
            if activations is not None:
                prediction = predict_tcn(fitted, temporal_features(activations)[None, :])[0]
                second, best = np.argsort(prediction)[-2:]
                label = THREE[best]
                if prediction[best] < .62 or prediction[best] - prediction[second] < .20:
                    label = "uncertain"
                if label != "rest":
                    emitted.append((onset, label))
    return emitted


def sliding_events(frames, fitted):
    clock_values = np.asarray([frame[1] for frame in frames])
    arrived = np.asarray([frame[2] for frame in frames])
    previous = np.asarray([frame[0] for frame in frames])
    split = np.where(np.diff(previous) != 1)[0] + 1
    bounds = [0, *split, len(frames)]
    threshold_variants = {"sliding_075": (.75, .25, 2), "sliding_062": (.62, .20, 2),
                          "sliding_055": (.55, .12, 1)}
    detected = {name: [] for name in threshold_variants}
    for left, right in zip(bounds, bounds[1:]):
        count = (right - left) // 2 * 2
        if count < 30:
            continue
        aligned = frames[left:left + count]
        raw = np.asarray([frame[3] for frame in aligned], dtype=np.float32).reshape(-1, 8)
        envelopes = temporal_features(raw)
        windows = np.lib.stride_tricks.sliding_window_view(envelopes, (15, 16))[:, 0, :, :][::2]
        scores = predict_tcn(fitted, windows.copy())
        chosen = np.argmax(scores, axis=1)
        margin = np.sort(scores, axis=1)[:, -1] - np.sort(scores, axis=1)[:, -2]
        positions = left + np.arange(len(scores)) * 4 + 29
        clocks = clock_values[positions]
        for name, (threshold, minimum_margin, required) in threshold_variants.items():
            residual = scores[np.arange(len(scores)), chosen]
            picks = np.where((residual >= threshold) & (margin >= minimum_margin), chosen, 0)
            active = previous_pick = streak = release = 0
            for i, pick in enumerate(picks):
                streak = streak + 1 if pick == previous_pick else 1
                previous_pick = pick
                if pick == 0:
                    release += 1
                    if release >= 2:
                        active = 0
                    continue
                release = 0
                if pick == active or streak < required:
                    continue
                begin = i - required + 1
                stamp = arrived[positions[begin]]
                clock = clocks[begin]
                offset = guess_clock_offset(frames, stamp, clock)
                detected[name].append(((clock + offset) / 1000 - 125, THREE[pick]))
                active = pick
    return detected


def peak_events(frames, fitted, stabilized=False):
    results = {"peak_20": [], "peak_15": []}
    ids = np.asarray([frame[0] for frame in frames])
    bounds = [0, *(np.where(np.diff(ids) != 1)[0] + 1), len(frames)]
    for left, right in zip(bounds, bounds[1:]):
        good = (right - left) // 2 * 2
        if good < 40:
            continue
        raw = np.asarray([frame[3] for frame in frames[left:left + good]], dtype=np.uint16).reshape(-1, 8)
        activity = signal.activity(raw)
        strength = np.zeros(len(activity))
        for i in range(0, len(activity), 96):
            context = activity[max(0, i - 250):min(i + 45, len(activity))]
            midpoint = np.quantile(context, .42, axis=0)
            scale = np.maximum(.11, 2.7 * np.median(np.abs(context - midpoint), axis=0))
            scored = (activity[i:i + 96] - midpoint) / scale
            strength[i:i + 96] = np.sort(scored, axis=1)[:, -3:].mean(axis=1)
        smooth = np.convolve(strength, [.2, .6, .2], mode="same")
        for name, threshold in (("peak_20", 2.), ("peak_15", 1.5)):
            peaks, _ = scipy_signal.find_peaks(smooth, height=threshold, prominence=threshold * .55, distance=9)
            starts = []
            proposed = []
            for peak in peaks:
                activation = peak
                while activation > max(0, peak - 6) and smooth[activation - 1] > .7:
                    activation -= 1
                delays = (2, 4, 6) if stabilized else (4,)
                begins = [max(0, (activation - delay) * signal.HOP) for delay in delays]
                if max(begins) + 480 > len(raw):
                    continue
                starts.append(activation)
                proposed.extend(temporal_features(raw[begin:begin + 480]) for begin in begins)
            if not proposed:
                continue
            scores = predict_tcn(fitted, np.asarray(proposed)).reshape(len(starts), -1, len(THREE)).mean(axis=1)
            for activation, probabilities in zip(starts, scores, strict=True):
                second, best = np.argsort(probabilities)[-2:]
                if best == 0 or probabilities[best] < .62 or probabilities[best] - probabilities[second] < .20:
                    continue
                _, clock, stamp, _ = frames[left + 2 * activation]
                offset = guess_clock_offset(frames, stamp, clock)
                results[name].append(((clock + offset) / 1000, THREE[best]))
    return results


def causal_peak_events(frames, quiet, start, fitted, threshold):
    gate = PeakGate(quiet, threshold)
    found = []
    clocks = []
    pending = []
    previous = None
    for seq, clock, stamp, part in frames:
        if previous is not None and seq != previous + 1:
            gate.clear()
            pending.clear()
            clocks.clear()
        previous = seq
        if stamp < start - 500:
            continue
        pending.extend(part)
        if len(pending) < signal.HOP:
            continue
        clocks.append((clock, stamp))
        result = gate.push(np.asarray(pending, dtype=np.uint16))
        pending.clear()
        if result is None:
            continue
        onset, windows = result
        scores = predict_tcn(fitted, np.asarray([temporal_features(raw) for raw in windows])).mean(axis=0)
        second, best = np.argsort(scores)[-2:]
        if best == 0 or scores[best] < .62 or scores[best] - scores[second] < .20:
            continue
        clock, stamp = clocks[onset]
        offset = guess_clock_offset(frames, stamp, clock)
        found.append(((clock + offset) / 1000, THREE[best]))
    return found


def score(test, emitted):
    counters = Counter()
    errors = Counter()
    for i, t in enumerate(test):
        label = t["label"]
        if label not in THREE:
            continue
        center = t["start_ms"] + 62.5  # Beat capture puts its onset about 128 samples into the selected window.
        upper = min(center + 220, test[i + 1]["start_ms"] - 30) if i + 1 < len(test) else center + 220
        section = [(when, guess) for when, guess in emitted if center - 88 <= when < upper]
        counters[label] += 1
        names = [name for _, name in section]
        if label == "rest":
            errors["rest_false"] += int(any(n in THREE[1:] for n in names))
        if label in THREE[1:]:
            matched = label in names
            errors[f"{label}:correct"] += int(matched)
            guesses = sum(n in THREE[1:] for n in names)
            errors[f"{label}:false_finger"] += int(not matched and guesses > 0)
            errors[f"{label}:missing_or_rejected"] += int(guesses == 0)
            errors["duplicate_accepted"] += max(0, guesses - 1)
    return {"labels": dict(counters), "events_in_cued_windows": dict(errors), "total_emissions": len(emitted)}


def evaluate_session(path, doc, start, end, fitted, alternate):
    frames = list(scan(path, start - 1650, end + 1150))
    if not frames:
        raise ValueError(f"Leerer Rohdaten-Ausschnitt für {doc['session_id']}.")
    try:
        quiet = signal.select_span(frames, start - 1300, start - 250).samples
    except signal.SignalError:
        return {"session": doc["session_id"], "error": "Gap in initial rest window"}
    test = sorted(doc["trials"], key=lambda t: t["start_ms"])
    baseline = gated_events(frames, quiet, start, fitted)
    stabilized = {"aug_" + name: found for name, found in peak_events(frames, alternate, stabilized=True).items()}
    variants = {**sliding_events(frames, fitted), **peak_events(frames, fitted), **stabilized,
                "causal_peak_20": causal_peak_events(frames, quiet, start, alternate, 2.),
                "causal_peak_15": causal_peak_events(frames, quiet, start, alternate, 1.5)}
    return {"session": doc["session_id"], "capture": path.name.split(".")[0],
            **score(test, baseline), "seconds": (end - start) / 1000,
            "sliding": {name: score(test, emitted) for name, emitted in variants.items()}}


def guess_clock_offset(frames, arrival, clock):
    """Approximate host time from the faster arrivals bordering a detected onset."""
    nearby = [f[2] * 1000 - f[1] for f in frames if arrival - 200 <= f[2] <= arrival + 50]
    return np.percentile(nearby, 15) if nearby else arrival * 1000 - clock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sessions = list(dossiers(args.beat, args.capture))
    groups = sorted({row[0] for row in sessions})
    aligned = [row for row in local_trials(args.beat) if row.label in THREE]
    reports = []
    for n, group in enumerate(groups):
        held = {doc["session_id"] for c, doc, _, _ in sessions if c == group}
        train = [row for row in aligned if row.group not in held]
        x = np.stack([temporal_features(t.samples) for t in train])
        y = np.asarray([THREE.index(t.label) for t in train])
        fitted = train_tcn(x, y, len(THREE), SEED + n)
        alternate = train_tcn(x, y, len(THREE), SEED + n, augment=True)
        for row in sessions:
            if row[0] == group:
                result = evaluate_session(*row, fitted, alternate)
                print(result["session"], result.get("events_in_cued_windows"), result.get("sliding"), flush=True)
                reports.append(result)
    total = sum((Counter(row.get("labels", {})) for row in reports), Counter())
    counts = sum((Counter(row.get("events_in_cued_windows", {})) for row in reports), Counter())
    variants = {name: dict(sum((Counter(row["sliding"][name]["events_in_cued_windows"]) for row in reports
                                if "sliding" in row), Counter()))
                for name in ("sliding_075", "sliding_062", "sliding_055", "peak_20", "peak_15", "aug_peak_20", "aug_peak_15",
                             "causal_peak_20", "causal_peak_15")}
    output = {"context": "historical user Beat, posture unspecified, retained cue windows only",
              "fold": "exclude an entire capture and all its ordered windows from training",
              "retail_raw_captures": len(groups), "labels": dict(total),
              "counts": dict(counts), "sliding": variants, "sessions": reports}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
