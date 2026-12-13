"""Extract EMG envelopes and finger-angle targets from the NEMAR BDF mirror."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

import numpy as np

from fist_features import BIN_SECONDS, envelopes


RATE = 2000
CURL = np.array([[5, 6, 7], [9, 10, 11], [13, 14, 15], [17, 18, 19]])
ALIGNMENT = re.compile(r"[A-Za-z0-9]+--sub-\d+")
FINGER_FEATURES = ("index", "middle", "ring", "little", "thumb", "spread")


def read_bdf(path):
    with path.open("rb") as stream:
        header = stream.read(256)
        if header[:8] != b"\xffBIOSEMI":
            raise ValueError(f"{path.name}: invalid BDF")
        n_channels = int(header[252:256])
        records = int(header[236:244])
        seconds_per_record = float(header[244:252])
        fields = {}
        for key, width in (("label", 16), ("transducer", 80), ("unit", 8), ("pmin", 8), ("pmax", 8),
                           ("dmin", 8), ("dmax", 8), ("prefilter", 80), ("count", 8), ("reserved", 32)):
            data = stream.read(n_channels * width)
            fields[key] = [data[i:i + width].decode("ascii").strip() for i in range(0, len(data), width)]
        if stream.tell() != int(header[184:192]) or seconds_per_record != 1:
            raise ValueError(f"{path.name}: BDF layout changed")
        labels = [f"emg{i}" for i in range(16)] + [f"joint{i}" for i in range(20)]
        indices = [fields["label"].index(name) for name in labels]
        counts = np.asarray(fields["count"], dtype=int)
        if any(counts[i] != RATE for i in indices):
            raise ValueError(f"{path.name}: unexpected sample rate")
        samples = np.frombuffer(stream.read(), dtype=np.uint8).reshape(records, counts.sum(), 3)
    starts = np.concatenate(([0], np.cumsum(counts)))
    raw = np.stack([samples[:, starts[i]:starts[i + 1], :] for i in indices], axis=2).astype(np.int32)
    digital = raw[..., 0] | raw[..., 1] << 8 | raw[..., 2] << 16
    digital = ((digital ^ 0x800000) - 0x800000).reshape(-1, len(indices))
    lo, hi, dlo, dhi = [np.asarray([float(fields[key][i]) for i in indices], dtype=np.float32)
                        for key in ("pmin", "pmax", "dmin", "dmax")]
    physical = (digital.astype(np.float32) - dlo) * ((hi - lo) / (dhi - dlo)) + lo
    return physical[:, :16], physical[:, 16:]


def targets(angles):
    """Estimate curl and spread from the officially ordered mocap joint angles."""
    fingers = np.clip(np.sum(np.abs(angles[..., CURL]) * [0.20, .58, .22], axis=-1) / 1.22, 0, 1)
    thumb = np.clip((np.abs(angles[..., 2]) * .55 + np.abs(angles[..., 3]) * .45) / .95, 0, 1)
    spread = np.clip(np.abs(angles[..., 4] - angles[..., 8]) / .50, 0, 1)
    return np.concatenate([fingers, thumb[..., None], spread[..., None]], axis=-1).astype(np.float32)


def convert(item):
    path, directory, spectral = item
    target = directory / (path.stem + ".npz")
    if target.is_file():
        return False
    emg, angles = read_bdf(path)
    size = round(RATE * BIN_SECONDS)
    if spectral:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from nelloz.hand_features import trace as spectral_trace
        trace = spectral_trace(emg, RATE)
    else:
        trace = envelopes(emg, RATE)
    # Most BDF annotations are pose reconstruction gaps. The original source
    # marks them as all-zero joint angles. Exclude every affected target bin.
    angles = angles[:len(trace) * size].reshape(-1, size, 20)
    invalid = (np.max(np.abs(angles), axis=-1) < 2e-5).mean(axis=-1) > .03
    y = targets(np.median(angles, axis=1))
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(stream, emg=trace.astype(np.float32), joints=y, invalid=invalid)
    tmp.replace(target)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--spectral", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = [path for path in sorted(args.raw.glob("*.bdf")) if ALIGNMENT.fullmatch(path.stem)
             and not (args.output / (path.stem + ".npz")).exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, _ in enumerate(pool.map(convert, ((path, args.output, args.spectral) for path in paths), chunksize=2), 1):
            if count % 25 == 0 or count == len(paths):
                print(f"emg2pose features: {count}/{len(paths)} recordings", flush=True)


if __name__ == "__main__":
    main()
