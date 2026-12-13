"""Convert NEMAR gesture releases into labeled, causal auxiliary EMG windows."""

import argparse
import csv
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from fist_features import BIN_SECONDS, CONTEXT, calibration, envelopes, normalized, save_group, windows


# Coarse classes 0 through 3 are shared with EPN and GRAB. FRL events keep their own labels.
FRL_LABELS = {name: 4 + i for i, name in enumerate((
    "index_press", "index_release", "middle_press", "middle_release",
    "thumb_in", "thumb_out", "thumb_up", "thumb_down", "thumb_click",
))}
OZDEMIR_LABELS = {"rest": 0, "grip": 1}


def read_bdf(stream, source):
    header = stream.read(256)
    if header[:8] != b"\xffBIOSEMI":
        raise ValueError("Expected 24-bit BDF")
    channels, records = int(header[252:256]), int(header[236:244])
    seconds = float(header[244:252])
    fields = {}
    for key, width in (("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8), ("pmax", 8),
                       ("dmin", 8), ("dmax", 8), ("filter", 80), ("samples", 8), ("reserved", 32)):
        data = stream.read(channels * width)
        fields[key] = [data[i:i + width].decode("ascii").strip() for i in range(0, len(data), width)]
    emg = [i for i, name in enumerate(fields["label"]) if name.upper().startswith("EMG")]
    take = emg[::2] if source == "meta-frl" else emg
    counts = np.asarray(fields["samples"], dtype=int)
    if len(take) != (8 if source == "meta-frl" else 4) or np.any(counts[take] / seconds != 2000):
        raise ValueError("Unexpected BDF electrode count or sampling rate")
    offsets = np.r_[0, counts.cumsum()]
    raw = np.frombuffer(stream.read(), dtype=np.uint8).reshape(records, counts.sum(), 3)
    result = np.empty((records * counts[take[0]], len(take)), dtype=np.float32)
    for col, channel in enumerate(take):
        samples = raw[:, offsets[channel]:offsets[channel + 1], :].reshape(-1, 3).astype(np.int32)
        digital = ((samples[:, 0] | samples[:, 1] << 8 | samples[:, 2] << 16) ^ 0x800000) - 0x800000
        lo, hi, dlo, dhi = [float(fields[key][channel]) for key in ("pmin", "pmax", "dmin", "dmax")]
        result[:, col] = (digital - dlo) * ((hi - lo) / (dhi - dlo)) + lo
    return envelopes(result, 2000)


def make_windows(levels, events, source):
    if source == "meta-frl":
        # Reference the low-activity envelope independently of the prompt labels.
        baseline = np.quantile(levels, .20, axis=0)
        baseline = np.maximum(baseline, np.median(baseline, axis=-1, keepdims=True) - 1.25)
    else:
        baseline = calibration([levels[round((float(row["onset"]) + .5) / BIN_SECONDS):
                                       round((float(row["onset"]) + 4.5) / BIN_SECONDS)]
                                for row in events if row["trial_type"] == "rest"])
    levels = normalized(levels, baseline)
    if levels.shape[-1] == 4:
        levels = np.pad(levels, ((0, 0), (0, 0), (0, 4)))
    x, y = [], []
    for row in events:
        start = float(row["onset"])
        if source == "meta-frl":
            label = FRL_LABELS.get(row["value"])
            if label is None:
                continue
            # Labels describe prompts. Use several causal windows after each prompt.
            first, last = start + .16, start + .48
        else:
            label = OZDEMIR_LABELS.get(row["trial_type"], 3)
            first, last = start + .6, start + float(row["duration"]) - .4
        ends = range(max(CONTEXT, round(first / BIN_SECONDS)), min(len(levels), round(last / BIN_SECONDS)) + 1, 2)
        if not ends:
            continue
        x.extend(windows(levels, ends))
        y.extend([label] * len(ends))
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("meta-frl", "ozdemir"))
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        members = set(archive.namelist())
        for name in sorted(members):
            if not name.endswith("_emg.bdf"):
                continue
            path = PurePosixPath(name)
            events_path = name.removesuffix("_emg.bdf") + "_events.tsv"
            if events_path not in members:
                raise ValueError(f"Missing event labels for {name}")
            person = int(path.name.split("_")[0].removeprefix("sub-"))
            output = args.output / f"{args.source}-{path.stem}.npz"
            if output.is_file():
                continue
            events = list(csv.DictReader(archive.read(events_path).decode("utf-8-sig").splitlines(), delimiter="\t"))
            with archive.open(name) as stream:
                levels = read_bdf(stream, args.source)
            x, y = make_windows(levels, events, args.source)
            if not y:
                raise ValueError(f"No usable labeled windows in {name}")
            save_group(output, x, y, person, "auxiliary", args.source)
            print(f"{args.source}: {path.stem} ({len(y)} windows)", flush=True)


if __name__ == "__main__":
    main()
