"""Reproduce the Nelloz Pocket isolated-gesture benchmarks on measured sEMG."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn

from . import morse, signal
from .pocket_signal import LOCAL, MIN_SAMPLES, PocketModel, temporal_features


THREE = LOCAL[:3]
SEED = 39562


@dataclass(frozen=True)
class Trial:
    group: str
    label: str
    samples: np.ndarray


def local_trials(folder):
    seen = set()
    result = []
    for path in sorted(folder.glob("*.session.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        profile = data["profile"]
        if (profile.get("synthetic") is not False or profile.get("sample_hz") != 2048
                or profile.get("source") != "meta-neural-band-tap-v1"):
            continue
        for item in data["trials"]:
            raw = np.asarray(item["samples"], dtype="<u2")
            if item["label"] not in LOCAL or raw.shape != (MIN_SAMPLES, 8):
                raise ValueError(f"Unerwartetes Messfenster in {path.name}")
            fingerprint = hashlib.sha256(raw.tobytes()).digest()
            if fingerprint in seen:
                raise ValueError(f"Doppeltes Signal in {path.name}")
            seen.add(fingerprint)
            result.append(Trial(data["session_id"], item["label"], raw))
    return result


def public_trials(files, channels):
    import h5py
    import pandas as pd

    labels = {"index_press": "index", "middle_press": "middle"}
    for path in sorted(set(files)):
        cues = pd.read_hdf(path, "prompts")
        stages = pd.read_hdf(path, "stages")
        group = path.stem.split("_dataset_", 1)[0].split("_user_", 1)[-1]
        with h5py.File(path) as file:
            data = file["data"]
            times = data.fields("time")[:]
            cue_times = np.sort(cues["time"].to_numpy())
            times_centers = [(row.time, labels[row.name]) for row in cues.itertuples() if row.name in labels
                             and not any(stage.start <= row.time < stage.end for stage in stages.itertuples()
                                         if "practice" in stage.name)]
            rest = [t for stage in stages.itertuples() if stage.name == "null"
                    for t in np.arange(stage.start + .35, stage.end - .35, .50)]
            for center in rest:
                i = cue_times.searchsorted(center)
                previous = cue_times[i - 1] if i else -np.inf
                following = cue_times[i] if i < len(cue_times) else np.inf
                if min(center - previous, following - center) >= .35:
                    times_centers.append((center, "rest"))
            for center, label in times_centers:
                first = int(times.searchsorted(center - .070))
                stop = first + MIN_SAMPLES
                if stop > len(times) or abs(float(times[stop - 1] - times[first]) - (MIN_SAMPLES - 1) / 2000) > .003:
                    continue
                window = data.fields("emg")[first:stop]
                if channels == 8:
                    window = window[:, ::2]
                yield Trial(group, label, window)


def summary_features(windows):
    spatial = windows - windows.mean(axis=2, keepdims=True)
    return np.concatenate((windows.mean(axis=1), windows.max(axis=1), windows.std(axis=1),
                           spatial[:, :5].mean(axis=1), spatial[:, 5:10].mean(axis=1),
                           spatial[:, 10:].mean(axis=1)), axis=1)


class CausalTCN(nn.Module):
    def __init__(self, features, outputs):
        super().__init__()
        self.project = nn.Conv1d(features, 32, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(32, 32, 3, dilation=dilation) for dilation in (1, 2, 4))
        self.head = nn.Linear(64, outputs)

    def forward(self, windows):
        x = self.project(windows.transpose(1, 2)).relu()
        for layer in self.blocks:
            x = x + layer(nn.functional.pad(x, (2 * layer.dilation[0], 0))).relu()
        return self.head(torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1))


def train_tcn(x, y, outputs, seed, augment=False, initial=None, frozen=False, rotate=False):
    torch.manual_seed(seed)
    mean = x.mean(axis=(0, 1))
    scale = np.maximum(.10, x.std(axis=(0, 1)))
    xx = torch.from_numpy((x - mean) / scale)
    yy = torch.tensor(y, dtype=torch.long)
    weights = torch.tensor(len(y) / (outputs * np.bincount(y, minlength=outputs)), dtype=torch.float32)
    model = CausalTCN(x.shape[-1], outputs)
    if initial is not None:
        model.load_state_dict(initial)
    if frozen:
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.015)
    for epoch in range(40):
        for batch in torch.randperm(len(xx)).split(64):
            views = xx[batch] + .07 * torch.randn_like(xx[batch])
            if augment:
                # Shifts and gain changes use measured windows as seeds.
                shift = int(torch.randint(-3, 4, ()).item())
                positions = (torch.arange(views.shape[1]) + shift).clamp(0, views.shape[1] - 1)
                views = views[:, positions]
                views += .24 * torch.randn(len(batch), 1, 1)
                views += .12 * torch.randn(len(batch), 1, views.shape[-1])
            if rotate:
                # Both envelopes need the same spatial re-indexing.
                turn = int(torch.randint(-1, 2, ()).item())
                views = views.reshape(*views.shape[:2], 2, -1).roll(turn, dims=-1).flatten(start_dim=2)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(views), yy[batch], weight=weights, label_smoothing=.04)
            loss.backward()
            optimizer.step()
    model.eval()
    return model, mean, scale


@torch.no_grad()
def predict_tcn(fitted, inputs):
    model, mean, scale = fitted
    scores = [model(torch.from_numpy((batch - mean) / scale)).softmax(1).numpy()
              for batch in np.array_split(inputs, max(1, (len(inputs) + 127) // 128))]
    return np.concatenate(scores)


def aggregate(truth, predicted, groups, labels):
    classes = range(len(labels))
    precision, recall, f1, counts = precision_recall_fscore_support(
        truth, predicted, labels=classes, zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=[*classes, len(labels)])[:len(labels)]
    fold_scores = [float(np.mean(predicted[groups == g] == truth[groups == g])) for g in np.unique(groups)]
    rng = np.random.default_rng(SEED)
    bounds = np.quantile(rng.choice(fold_scores, (2000, len(fold_scores)), replace=True).mean(axis=1), [.025, .975])
    return {"accuracy": float(np.mean(predicted == truth)), "macro_f1": float(f1.mean()),
            "session_mean_accuracy": float(np.mean(fold_scores)), "session_bootstrap_95": bounds.tolist(),
            "session_accuracy": dict(zip(np.unique(groups).tolist(), fold_scores, strict=True)),
            "rest_false_activation": int(matrix[0, 1:len(labels)].sum()) / max(1, counts[0]),
            "rejected": int(matrix[:, -1].sum()),
            "confusion_rows_truth": matrix.tolist(), "per_class": {
                name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                       "count": int(counts[i])} for i, name in enumerate(labels)}}


def benchmark(trials, labels, tcn=True):
    trials = [trial for trial in trials if trial.label in labels]
    groups = np.asarray([trial.group for trial in trials])
    y = np.asarray([labels.index(trial.label) for trial in trials])
    temporal = np.stack([temporal_features(trial.samples) for trial in trials])
    summary = summary_features(temporal)
    spatial = np.asarray([morse.gesture_features([trial.samples]) for trial in trials])
    models = {
        "Nelloz-Formmittelpunkte": (make_pipeline(StandardScaler(), NearestCentroid()), spatial),
        "LibEMG-LDA-Prinzip": (make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")), summary),
        "Logistische Regression": (make_pipeline(StandardScaler(), LogisticRegression(C=.08, class_weight="balanced",
                                                                                      max_iter=500)), summary),
        "RBF-SVM": (make_pipeline(StandardScaler(), SVC(C=3, gamma="scale", class_weight="balanced")), summary),
        "Extra Trees": (ExtraTreesClassifier(n_estimators=180, min_samples_leaf=2, class_weight="balanced",
                                              random_state=SEED, n_jobs=2), summary),
    }
    if len(set(groups)) < 2:
        raise ValueError("Für einen getrennten Benchmark sind mindestens zwei Aufnahmen nötig.")
    scores = {}
    for name in (*models, *(("Pocket-TCN",) if tcn else ())):
        prediction = np.full(len(y), -1)
        probabilities = np.empty((len(y), len(labels))) if name == "Pocket-TCN" else None
        elapsed = []
        for n, group in enumerate(sorted(set(groups))):
            test = groups == group
            train = ~test
            if len(np.unique(y[train])) != len(labels):
                raise ValueError("Mindestens eine Geste fehlt im Trainingssplit.")
            if name == "Pocket-TCN":
                fitted = train_tcn(temporal[train], y[train], len(labels), SEED + n)
                start = perf_counter()
                probabilities[test] = predict_tcn(fitted, temporal[test])
                prediction[test] = probabilities[test].argmax(1)
            else:
                base, features = models[name]
                fitted = clone(base).fit(features[train], y[train])
                start = perf_counter()
                prediction[test] = fitted.predict(features[test])
            elapsed.append(1000 * (perf_counter() - start) / test.sum())
        scores[name] = {**aggregate(y, prediction, groups, labels), "batch_predict_ms_per_window_median":
                        float(np.median(elapsed))}
        if probabilities is not None:
            ranking = np.sort(probabilities, axis=1)
            high, second = ranking[:, -1], ranking[:, -2]
            thresholds = []
            for floor, margin in ((.50, .10), (.62, .20), (.75, .25), (.90, .45)):
                accepted = (high >= floor) & (high - second >= margin)
                final = np.where(accepted, prediction, len(labels))
                summary = aggregate(y, final, groups, labels)
                thresholds.append({"score": floor, "margin": margin, "coverage": float(accepted.mean()),
                                   "accuracy_within_accepted": float(np.mean(y[accepted] == final[accepted]))
                                   if any(accepted) else None, "results": summary})
            scores[name]["thresholds"] = thresholds
        print(f"{name}: accuracy {scores[name]['accuracy']:.3f}, macro F1 {scores[name]['macro_f1']:.3f}",
              flush=True)
    return {"labels": labels, "trials": len(y), "groups": len(set(groups)), "counts": dict(Counter(t.label for t in trials)),
            "split": "leave one complete recording/group out", "models": scores}


def save_model(trials, path, labels=LOCAL, augment=False):
    trials = [trial for trial in trials if trial.label in labels]
    x = np.stack([temporal_features(t.samples) for t in trials])
    y = np.asarray([labels.index(t.label) for t in trials])
    fitted, mean, scale = train_tcn(x, y, len(labels), SEED, augment=augment)
    export_model(trials, path, labels, (fitted, mean, scale), {"augmentation": augment})


def export_model(trials, path, labels, fitted, provenance):
    model, mean, scale = fitted
    payload = {"format": "nelloz-pocket-tcn-v1", "labels": labels, "window_samples": MIN_SAMPLES,
               "mean": mean.tolist(), "scale": scale.tolist(), "weights": model.state_dict(),
               "recordings": sorted({t.group for t in trials}), **provenance}
    pending = path.with_suffix(".pending")
    torch.save(payload, pending)
    pending.replace(path)
    portable = path.with_suffix(".npz")
    pending = portable.with_suffix(".pending")
    with pending.open("wb") as file:
        np.savez_compressed(file, mean=mean, scale=scale, labels=labels, format="nelloz-pocket-tcn-v1",
                            **{key: value.detach().numpy() for key, value in model.state_dict().items()})
    portable_model = PocketModel(pending)
    examples = np.stack([temporal_features(trial.samples) for trial in trials[:5]])
    expected = predict_tcn(fitted, examples)
    predicted = np.stack([portable_model.predict(trial.samples) for trial in trials[:5]])
    np.testing.assert_allclose(predicted, expected, atol=1e-5)
    pending.replace(portable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--beat", type=Path)
    source.add_argument("--public", type=Path, nargs="+")
    parser.add_argument("--channels", type=int, choices=(8, 16), default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-model", type=Path)
    parser.add_argument("--skip-tcn", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.beat:
        local = local_trials(args.beat)
        results = {"source": "historical user Beat windows", "recording_positions": "not labelled in historical data",
                   "five_labels": benchmark(local, LOCAL, not args.skip_tcn),
                   "three_labels": benchmark(local, THREE, not args.skip_tcn)}
        if args.save_model:
            save_model(local, args.save_model)
            save_model(local, args.save_model.with_stem(args.save_model.stem + "-sprint"), THREE)
            save_model(local, args.save_model.with_name("pocket-peak-sprint.pt"), THREE, augment=True)
    else:
        trials = list(public_trials(args.public, args.channels))
        results = {"source": "Meta Generic Neuromotor Interface research-band cue windows", "channels": args.channels,
                   "three_labels": benchmark(trials, THREE, not args.skip_tcn)}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
