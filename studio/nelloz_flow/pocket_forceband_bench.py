"""Benchmark the published ForceBand weights and their EMG-only encoder transfer."""

import argparse
from dataclasses import replace
import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import h5py
import numpy as np
from scipy import signal
from threadpoolctl import threadpool_limits
import torch

from .pocket_bench import SEED, THREE, local_trials, summary_features
from .pocket_continuous import dossiers
from .pocket_public import fit_probe
from .pocket_signal import temporal_features


REVISION = "4e02176289acb3b70121ead16f3d1272a0b0d67d"
CHECKPOINT = "f528b3fb72ee7ea3edebb03ca77e24e7fd66d08322fb3a95601dfc947176f01a"
FINGERS = ("thumb", "index", "middle", "ring", "little")


def load_model(root, deps):
    weights = root / "checkpoints" / "emg2force_prevforce_dinov2.ckpt"
    with weights.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if digest != CHECKPOINT:
        raise ValueError("Die ForceBand-Prüfsumme stimmt nicht mit der veröffentlichten Git-LFS-Referenz überein.")
    sys.path.insert(0, str(deps))
    # Load the published inference modules without the package's optional Lightning entry points.
    spec = importlib.machinery.ModuleSpec("emg2force", loader=None, is_package=True)
    spec.submodule_search_locations = [str(root / "emg2force")]
    sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    from emg2force.model import build_force_model
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = build_force_model(use_prev_force=cfg["use_prev_force"], out_channels=cfg["num_forces"],
                              backbone=cfg["backbone_timm_id"], pretrained_backbone=False)
    model.load_state_dict({key.removeprefix("model."): value for key, value in ckpt["state_dict"].items()}, strict=True)
    return model.eval(), cfg


def validation_paths(root):
    names = (root / "data/splits/val.txt").read_text(encoding="utf-8").splitlines()
    return [root / name.strip() for name in names if name.strip()]


def read_native(path):
    with h5py.File(path) as handle:
        table = handle["forceband/timeseries"]
        if isinstance(table, h5py.Dataset):
            records = table[:]
            return records["time"], records["emg"], records["imu"], records["force"]
        return tuple(table[key][:] for key in ("timestamps", "emg", "imu", "force"))


def signal_audit(stamps, emg):
    steps = np.diff(stamps)
    first = emg[:, 0]
    return {"rows": len(emg), "timestamp_rate_hz": float(1 / np.median(steps[steps > 0])),
            "first_channel_min": float(first.min()), "first_channel_max": float(first.max()),
            "first_channel_integer_fraction": float(np.mean(first == np.round(first))),
            "first_channel_step_0_or_1_mod256_fraction": float(np.isin(np.diff(first) % 256, (0, 1)).mean())}


def regression(prediction, actual):
    err = prediction - actual
    total = np.sum((actual - actual.mean(axis=0)) ** 2, axis=0)
    return {name: {"mae": float(abs(err[:, i]).mean()), "rmse": float(np.sqrt(np.mean(err[:, i] ** 2))),
                   "r2": float(1 - np.sum(err[:, i] ** 2) / total[i]) if total[i] > 0 else None}
            for i, name in enumerate(FINGERS)}


@torch.inference_mode()
def native_benchmark(root, model, cfg):
    length = cfg["window_length"]
    combined = {"as_published": [], "without_imu_or_previous_force": []}
    targets = []
    checked = {}
    for path in validation_paths(root):
        stamps, emg, imu, force = read_native(path)
        if emg.shape != (len(stamps), 8) or imu.shape != (len(stamps), 10) or force.shape != (len(stamps), 5):
            raise ValueError(f"{path.name}: unexpected native force sample dimensions")
        n = len(stamps) // length
        predictions = {key: [] for key in combined}
        for i in range(n):
            first, last = i * length, (i + 1) * length
            interval = np.s_[first:last]
            inputs = torch.from_numpy(np.concatenate((emg[interval], imu[interval]), axis=1).T[None].copy())
            prev = torch.from_numpy(force[first - 1:first].copy()) if first else torch.zeros(1, len(FINGERS))
            prediction, _, _ = model({"input": inputs, "prev_force": prev})
            predictions["as_published"].append(prediction.squeeze(0).T.numpy())
            inputs[:, 8:] = 0
            prediction, _, _ = model({"input": inputs})
            predictions["without_imu_or_previous_force"].append(prediction.squeeze(0).T.numpy())
        actual = force[:n * length]
        targets.append(actual)
        individual = {}
        for mode, rows in predictions.items():
            trial = np.concatenate(rows)
            combined[mode].append(trial)
            individual[mode] = regression(trial, actual)
        checked[path.name] = {"data": signal_audit(stamps, emg), "metrics": individual}
        print(path.name, checked[path.name]["data"], flush=True)
    actual = np.concatenate(targets)
    return {"native_config": cfg, "per_session": checked, "samples": len(actual),
            "overall": {name: regression(np.concatenate(values), actual) for name, values in combined.items()},
            "protocol": "Native released validation recordings, non-overlapping complete configured windows. "
                        "The reference uses measured sEMG and IMU plus measured preceding force. "
                        "The ablation replaces IMU and preceding force with zero on the same recordings."}


def encoder_input(trials, model, bandpass):
    data = np.stack([t.samples.T for t in trials]).astype(np.float32)
    data -= data.mean(axis=-1, keepdims=True)
    data = signal.resample_poly(data, 125, 256, axis=-1)
    if bandpass:
        sos = signal.butter(4, (5, 50), btype="bandpass", fs=1000, output="sos")
        data = signal.sosfiltfilt(sos, data, axis=-1).astype(np.float32)
    padding = max(0, model.n_fft // 2 + 1 - data.shape[-1])
    return torch.from_numpy(np.pad(data, ((0, 0), (0, 0), (padding // 2, padding - padding // 2)), mode="reflect"))


@torch.inference_mode()
def embed(encoder, data):
    rows = []
    for batch in data.split(8):
        features = encoder(batch)
        rows.append(torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=-1).numpy())
    return np.concatenate(rows)


def retail_benchmark(model, cfg, beat, capture, bandpass):
    from emg2force.encoder import SpectroDINOEncoder

    trials = [trial for trial in local_trials(beat) if trial.label in THREE]
    session_to_archive = {doc["session_id"]: path.name for path, doc, _, _ in dossiers(beat, capture)}
    included = [i for i, row in enumerate(trials) if row.group in session_to_archive]
    archive_trials = [replace(trials[i], group=session_to_archive[trials[i].group]) for i in included]
    if len({trial.group for trial in archive_trials}) < 2:
        raise ValueError("Für den Rohmitschnittvergleich fehlen getrennte Aufnahmen.")

    def compare(vectors):
        return {"held_round": fit_probe(vectors, trials), "held_archive": fit_probe(vectors[included], archive_trials)}

    features = summary_features(np.stack([temporal_features(trial.samples) for trial in trials]))
    results = {"local_envelope_linear": compare(features)}
    pretrained = model.network.spectro_encoder
    inputs = encoder_input(trials, pretrained, bandpass)
    torch.manual_seed(SEED)
    random = SpectroDINOEncoder(dino_model_name=cfg["backbone_timm_id"], pretrained_backbone=False).eval()
    for name, encoder in (("forceband", pretrained), ("same_architecture_random", random)):
        start = perf_counter()
        vectors = embed(encoder, inputs)
        inference_seconds = perf_counter() - start
        results[name] = {**compare(vectors), "cpu_encoder_seconds": inference_seconds}
        print(name, {split: row["results"]["accuracy"] for split, row in results[name].items()
                     if split.startswith("held")}, flush=True)
    return {"results": results, "encoded_samples": inputs.shape[-1],
            "adapter_bandpass_hz": [5, 50] if bandpass else None,
            "protocol": "The published EMG-only spectrogram branch remains frozen. Real eight-channel, 480-sample "
                        "retail sEMG windows are DC centered and resampled 2048→1000 Hz, with enough edge reflection "
                        "for the original STFT. Pooled embeddings feed the same linear classifier and group splits "
                        "as the existing TinyMyo comparison. No IMU or force values are manufactured and the force "
                        "prediction head is not used. Cued classes are rest, index and middle. Start detection, "
                        "unrestricted text and pocket use are outside this isolated-window comparison."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--deps", type=Path, required=True)
    parser.add_argument("--beat", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--bandpass", action="store_true", help="use the published dataset's 5–50 Hz band")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.native and (args.beat is None or args.capture is None):
        parser.error("--beat and --capture are required for retail transfer")
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        model, config = load_model(args.root, args.deps)
        measured = (native_benchmark(args.root, model, config) if args.native else
                    retail_benchmark(model, config, args.beat, args.capture, args.bandpass))
    report = {"revision": REVISION, "checkpoint_sha256": CHECKPOINT, **measured}
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
