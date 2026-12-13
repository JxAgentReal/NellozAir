"""Compare eight-channel sEMG encoders across recording visits in GRABMyoFlow."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
import wfdb

from .pocket_bench import SEED, Trial
from .pocket_signal import MIN_SAMPLES
from .pocket_tinymyo_bench import MODEL_NAMES, encode, inputs, load_encoder


RATE = 2048
CLASSES = ("rest", "index", "little")
GESTURES = (17, 4, 3)
CHANNELS = ("W1", "W2", "W4", "W5", "W7", "W8", "W10", "W11")
VISITS = (1, 2, 3)
REPETITIONS = tuple(range(1, 8))
SOURCE = "https://doi.org/10.13026/ah52-zq51"


def read_trials(root, participants):
    trials = []
    for participant in participants:
        for day in VISITS:
            subject = f"session{day}_participant{participant}"
            directory = root / "static_extension_WFDB" / f"session{day}" / subject
            for gesture, label in zip(GESTURES, CLASSES, strict=True):
                for repetition in REPETITIONS:
                    path = directory / f"{subject}_gesture{gesture}_trial{repetition}"
                    header = wfdb.rdheader(str(path))
                    if header.fs != RATE or header.sig_len != 5 * RATE:
                        raise ValueError(f"{path}: unexpected sampling rate or recording length")
                    start = (header.sig_len - MIN_SAMPLES) // 2
                    channels = [header.sig_name.index(name) for name in CHANNELS]
                    record = wfdb.rdrecord(str(path), sampfrom=start, sampto=start + MIN_SAMPLES, channels=channels)
                    if tuple(record.sig_name) != CHANNELS or not np.isfinite(record.p_signal).all():
                        raise ValueError(f"{path}: invalid recording channels or samples")
                    trials.append(Trial(str(participant), label, record.p_signal.astype(np.float32)))
    return trials


def log_band_power(trials):
    samples = np.stack([row.samples for row in trials])
    samples -= samples.mean(axis=1, keepdims=True)
    window = np.hanning(MIN_SAMPLES)
    power = np.square(np.abs(np.fft.rfft(samples * window[None, :, None], axis=1)))
    frequencies = np.fft.rfftfreq(MIN_SAMPLES, 1 / RATE)
    return np.concatenate([
        np.log(np.maximum(power[:, (frequencies >= low) & (frequencies < high)].mean(axis=1), 1e-14))
        for low, high in ((20, 85), (85, 180), (180, 450))
    ], axis=1)


def count(test, centroids):
    distance = np.sum((test[:, :, None, :] - centroids[None, None, :, :]) ** 2, axis=-1)
    predicted = distance.argmin(axis=-1)
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    truth = np.broadcast_to(np.arange(len(CLASSES))[:, None], predicted.shape)
    np.add.at(matrix, (truth, predicted), 1)
    return matrix


def metric(matrix):
    expected = matrix.sum(axis=1)
    correct = np.diag(matrix)
    return {
        "trials": int(expected.sum()),
        "correct": int(correct.sum()),
        "accuracy": float(correct.sum() / expected.sum()),
        "rest_errors": int(expected[0] - correct[0]),
        "per_class": {
            label: {"correct": int(hits), "trials": int(n)}
            for label, hits, n in zip(CLASSES, correct, expected, strict=True)
        },
        "confusion_true_by_predicted": matrix.tolist(),
    }


def compare(vectors, participants):
    days = vectors.reshape(len(participants), len(VISITS), len(CLASSES), len(REPETITIONS), -1)
    all_matrices = {}
    per_visit = {}
    for participant, days_raw in zip(participants, days, strict=True):
        scale = StandardScaler().fit(days_raw[0].reshape(-1, days_raw.shape[-1]))
        days_scaled = scale.transform(days_raw.reshape(-1, days_raw.shape[-1])).reshape(days_raw.shape)
        source = days_scaled[0]
        source_centroids = source.mean(axis=1)
        visit_results = {}
        for visit, target in zip(VISITS[1:], days_scaled[1:], strict=True):
            anchor = target[:, :2].mean(axis=1)
            rest_shift = anchor[0] - source_centroids[0]
            conditions = {
                "day1_only": source_centroids,
                "two_rest_examples": source_centroids + rest_shift,
                "one_per_class": (source_centroids + target[:, 0]) / 2,
                "two_per_class": (source_centroids + anchor) / 2,
                "today_only_two_per_class": anchor,
            }
            if visit == VISITS[-1]:
                conditions["two_prior_days"] = days_scaled[:2].mean(axis=(0, 2))
            matrices = {mode: count(target[:, 2:], centroids) for mode, centroids in conditions.items()}
            visit_results[str(visit)] = {mode: metric(matrix) for mode, matrix in matrices.items()}
            for mode, matrix in matrices.items():
                all_matrices.setdefault(mode, {}).setdefault(participant, []).append(matrix)
        per_visit[str(participant)] = visit_results
    results = {}
    for mode, grouped in all_matrices.items():
        participant_matrices = np.asarray([np.sum(rows, axis=0) for rows in grouped.values()])
        results[mode] = metric(participant_matrices.sum(axis=0))
        participant_accuracies = np.trace(participant_matrices, axis1=1, axis2=2) / participant_matrices.sum(axis=(1, 2))
        rng = np.random.default_rng(SEED)
        selected = rng.integers(0, len(participants), (10_000, len(participants)))
        results[mode]["participant_bootstrap_ci95"] = np.quantile(
            participant_accuracies[selected].mean(axis=1), (.025, .975)).tolist()
        if mode != "day1_only":
            matching_visits = (str(VISITS[-1]),) if mode == "two_prior_days" else tuple(map(str, VISITS[1:]))
            baseline = np.asarray([
                np.mean([per_visit[str(person)][visit]["day1_only"]["accuracy"] for visit in matching_visits])
                for person in participants
            ])
            differences = participant_accuracies - baseline
            results[mode]["difference_from_day1_only"] = {
                "gain": float(differences.mean()),
                "participant_bootstrap_ci95": np.quantile(differences[selected].mean(axis=1), (.025, .975)).tolist(),
                "participants_improved": int((differences > 1e-8).sum()),
                "participants_worse": int((differences < -1e-8).sum()),
            }
    return {"aggregate": results, "individual_visits": per_visit}


def benchmark(root, tiny_models, participants):
    trials = read_trials(root, participants)
    results = {"log_band_power": compare(log_band_power(trials), participants)}
    for name in results:
        print(name, {mode: stats["correct"] for mode, stats in results[name]["aggregate"].items()}, flush=True)
    if tiny_models:
        sys.path[:0] = [str(tiny_models / "BioFoundation"), str(tiny_models / "deps")]
        data = inputs(trials)
        for name in MODEL_NAMES:
            model = load_encoder(tiny_models, name, pretrained=True)
            results[name] = compare(encode(model, data), participants)
            results[name]["checkpoint_sha256"] = hashlib.sha256(
                (tiny_models / (name + ".safetensors")).read_bytes()).hexdigest()
            print(name, {mode: stats["correct"] for mode, stats in results[name]["aggregate"].items()}, flush=True)
    return {
        "dataset": SOURCE,
        "participants": participants,
        "recordings": len(trials),
        "class_order": CLASSES,
        "gesture_ids": dict(zip(CLASSES, GESTURES, strict=True)),
        "wrist_channels": CHANNELS,
        "raw_window_samples": MIN_SAMPLES,
        "protocol": "Single central 234-ms window per static trial. Day 1 repetitions 1–7 define a per-person "
                    "feature scaler and reference class centroids. Days 2 and 3 repetitions 3–7 are held out "
                    "under all conditions. One or two labelled repetitions per class from the target day are "
                    "averaged with the source centroid at equal weight. The rest-only condition translates "
                    "all centroids by the observed rest shift. Two prior days uses days 1 and 2 to predict "
                    "day 3 and only applies to that day. Both TinyMyo encoders use the existing Pocket input "
                    "adapter and stay frozen. No onset detection, continuous sequence, or pocket data.",
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tiny-models", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        report = benchmark(args.root, args.tiny_models, tuple(range(44, 64)))
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
