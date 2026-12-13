"""Prepare device-independent, causal EMG envelopes for model training."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
import zlib

import numpy as np
from scipy.signal import butter, sosfilt


BIN_SECONDS = .064
CONTEXT = 5
POSES = ("rest", "fist", "open", "other")
EPN_LABELS = {"noGesture": 0, "fist": 1, "open": 2, "waveIn": 3, "waveOut": 3, "pinch": 3}
GRAB_LABELS = {15: 2, 16: 1, 17: 0}
GRAB_NAME = re.compile(r"session(\d+)_participant(\d+)_gesture(\d+)_trial(\d+)")


@lru_cache(maxsize=4)
def bandpasses(rate):
    return [butter(2, band, fs=rate, btype="bandpass", output="sos").astype(np.float32)
            for band in ((18, 45), (45, 85))]


def envelopes(samples, rate, native=False):
    """Return log-RMS envelopes. Each output bin uses past samples only."""
    size = round(rate * BIN_SECONDS)
    count = len(samples) // size
    data = np.asarray(samples[:count * size], dtype=np.float32)
    data = data - data[0] if count else data
    channels = data.shape[1]
    streams = [sosfilt(coefficients, data, axis=0) for coefficients in bandpasses(rate)]
    if native:
        streams.append(np.diff(data, axis=0, prepend=data[:1]))
    levels = []
    for window in streams:
        energy = np.mean(window.reshape(count, size, channels) ** 2, axis=1)
        floor = max(1e-20, float(np.median(energy)) * 1e-5) if count else 1e-20
        levels.append(.5 * np.log10(np.maximum(energy, floor)))
    return np.stack(levels, axis=1)


def calibration(refs):
    baseline = np.median(np.concatenate(refs), axis=0)
    channel_floor = np.median(baseline, axis=-1, keepdims=True) - 1.25
    return np.maximum(baseline, channel_floor).astype(np.float32)


def windows(trace, centers=None):
    if len(trace) < CONTEXT:
        return np.empty((0, CONTEXT, *trace.shape[1:]), dtype=np.float32)
    if centers is None:
        centers = range(CONTEXT, len(trace) + 1)
    return np.stack([trace[end - CONTEXT:end] for end in centers], axis=0)


def normalized(data, baseline):
    return np.clip(data - baseline, -1.5, 2.8)


def save_group(output, x, y, subject, split, source):
    tmp = output.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, x=np.asarray(x, dtype=np.float16), y=np.asarray(y, dtype=np.int8),
                 subject=subject, split=split, source=source)
    tmp.replace(output)


def epn_subject(file, output):
    split, subject = file.stem.split("-")
    target = output / f"epn-{split}-{subject}.npz"
    if target.exists():
        return False
    doc = json.loads(zlib.decompress(file.read_bytes(), -15))
    rate = int(doc["generalInfo"]["samplingFrequencyInHertz"])
    trials = list(doc["trainingSamples"].values())
    refs = [row for row in trials if row.get("gestureName") == "noGesture"][:3]

    def signal(row):
        return np.asarray([row["emg"][f"ch{i}"] for i in range(1, 9)], dtype=np.float32).T

    baseline = calibration([envelopes(signal(row)[100:500], rate)[3:] for row in refs])
    ref_ids = {id(row) for row in refs}
    x, y = [], []
    for row in trials:
        if id(row) in ref_ids:
            continue
        label = EPN_LABELS.get(row.get("gestureName"))
        if label is None:
            continue
        samples = signal(row)
        onset = int(row["startPointforGestureExecution"])
        start = max(0, onset - round(rate * .22))
        segment = samples[start:min(len(samples), onset + round(rate * 1.3))]
        trace = normalized(envelopes(segment, rate), baseline)
        first = max(CONTEXT, round((onset - start) / (rate * BIN_SECONDS)) + 5)
        last = min(len(trace), first + 12)
        if first >= last:
            continue
        ends = np.arange(first, last)
        if label:
            local = np.mean(np.clip(trace, -.2, None), axis=(1, 2))
            activity = np.convolve(local, np.ones(CONTEXT) / CONTEXT, mode="valid")
            peak = int(ends[activity[ends - CONTEXT].argmax()])
        else:
            peak = int(ends[len(ends) // 2])
        choices = sorted({max(first, peak - 2), peak, min(last - 1, peak + 2)})
        x.extend(windows(trace, choices))
        y.extend([label] * len(choices))
    if not x:
        raise ValueError(f"No usable EMG in {file.name}")
    save_group(target, x, y, int(subject.removeprefix("user")), split, "epn")
    return True


def grab_record(file):
    header = file.with_suffix(".hea").read_text(encoding="ascii").splitlines()
    decoded = np.fromfile(file, dtype="<i2").reshape(-1, 32).astype(np.float32)
    gains = [re.fullmatch(r"([^(]+)\((-?\d+)\)/mV", line.split()[2]) for line in header[1:33]]
    decoded -= np.array([int(item[2]) for item in gains], dtype=np.float32)
    decoded /= np.array([float(item[1]) for item in gains], dtype=np.float32)
    trace = envelopes(decoded, 2048)
    # Average the log envelopes of the two electrode rings within each site.
    # For the wrist pair of six-channel rings, interpolate around the ring.
    wrist = .5 * (trace[..., 17:23] + trace[..., 25:31])
    positions = np.arange(8) * (6 / 8)
    left = positions.astype(int)
    mix = positions - left
    wrist8 = wrist[..., left] * (1 - mix) + wrist[..., (left + 1) % 6] * mix
    forearm = .5 * (trace[..., :8] + trace[..., 8:16])
    return wrist8.astype(np.float32), forearm


def grab_group(key, files, output):
    day, subject = key
    target = output / f"grab-day{day}-user{subject}.npz"
    if target.exists():
        return False
    rest = [file for gesture, trial, file in files if gesture == 17 and trial == 1]
    if len(rest) != 1:
        return False
    reference = [calibration([trace[4:]]) for trace in grab_record(rest[0])]
    x, y = [], []
    for gesture, trial, file in files:
        if file == rest[0]:
            continue
        label = GRAB_LABELS.get(gesture, 3)
        for trace, base in zip(grab_record(file), reference):
            seq = normalized(trace, base)
            edges = range(CONTEXT + 3, len(seq) - 2, 4)
            x.extend(windows(seq, edges))
            y.extend([label] * len(edges))
    if x:
        save_group(target, x, y, subject, str(day), "grab")
    return bool(x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(epn_subject, file, args.output)
             for file in sorted((args.raw / "epn").glob("*.deflate"))]
    groups = defaultdict(list)
    for file in (args.raw / "grab").glob("*.seg"):
        day, sub, gesture, trial = map(int, GRAB_NAME.fullmatch(file.stem).groups())
        groups[(day, sub)].append((gesture, trial, file))
    for key, files in sorted(groups.items()):
        # An interrupted download must not produce an incomplete cached group.
        if len(files) >= 11:
            tasks.append((grab_group, key, sorted(files), args.output))
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for created in executor.map(run, tasks):
            completed += created
            if created and completed % 25 == 0:
                print(f"Prepared {completed} recording groups", flush=True)
    print(f"Prepared {completed} new groups, {len(list(args.output.glob('*.npz')))} total", flush=True)


def run(task):
    call, *args = task
    return call(*args)


if __name__ == "__main__":
    main()
