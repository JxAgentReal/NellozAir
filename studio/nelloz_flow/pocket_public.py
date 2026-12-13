"""Published Meta checkpoint and emg2qwerty transfer comparisons."""

import argparse
from collections import Counter
from functools import partial
import importlib.util
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from .pocket_bench import SEED, THREE, aggregate, local_trials
from .transfer import Backbone, adapt_wrist


def published_meta(folder):
    spec = importlib.util.spec_from_file_location("published_meta_networks", folder / "meta_networks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    additions = [(getattr(module, name), f"generic_neuromotor_interface.networks.{name}")
                 for name in ("DiscreteGesturesArchitecture", "ReinhardCompression")]
    additions.extend((nn.LSTM, nn.Linear, nn.LayerNorm, nn.Conv1d, nn.Dropout, nn.ReLU, torch.optim.Adam, partial))
    with torch.serialization.safe_globals(additions):
        state = torch.load(folder / "model_checkpoint.ckpt", map_location="cpu", weights_only=True)["state_dict"]
    model = module.DiscreteGesturesArchitecture()
    prefix = "network."
    model.load_state_dict({key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)})
    return model.eval()


def matches(truth_times, estimate_times, max_error=.175):
    hits = 0
    j = 0
    for truth in truth_times:
        while j < len(estimate_times) and estimate_times[j] < truth - max_error:
            j += 1
        if j < len(estimate_times) and estimate_times[j] <= truth + max_error:
            hits += 1
            j += 1
    return hits


@torch.no_grad()
def public_meta(folder, seconds):
    model = published_meta(folder)
    labels = {"index_press": 0, "middle_press": 2}
    results = {}
    for path in sorted(folder.glob("discrete_gestures*.hdf5")):
        cues = pd.read_hdf(path, "prompts")
        stages = pd.read_hdf(path, "stages")
        stages = stages[stages["name"].str.startswith("pinch_release_static_")]
        counters = {str(n): Counter() for n in (16, 8)}
        by_posture = []
        with h5py.File(path) as file:
            data = file["data"]
            frames = data.fields("time")[:]
            for stage in stages.itertuples():
                start = stage.start + 1
                end = min(start + seconds, stage.end - .1)
                if end - start < 3:
                    continue
                first, last = frames.searchsorted([start, end])
                variants = {}
                for channels in (16, 8):
                    estimates = {label: [] for label in labels}
                    prev = {label: False for label in labels}
                    interval = perf_counter()
                    for offset in range(first, last - 1_000, 14_000):
                        finish = min(last, offset + 14_000)
                        left = max(0, offset - 2_000)
                        values = data.fields("emg")[left:finish]
                        if channels == 8:
                            values = np.repeat(values[:, ::2], 2, axis=1)
                        scores = model(torch.from_numpy(values.T.copy()).unsqueeze(0))[0].sigmoid().numpy()
                        clocks = frames[left + 20:finish:10]
                        keep = (clocks >= frames[offset]) & (clocks < frames[finish - 1])
                        clocks = clocks[keep]
                        for label, i in labels.items():
                            active = scores[i, keep] >= .50
                            peaks = np.flatnonzero(active & ~np.r_[prev[label], active[:-1]])
                            prev[label] = bool(active[-1])
                            estimates[label].extend(clocks[peaks].tolist())
                    table = {}
                    for label in labels:
                        truth = sorted(cues.loc[(cues["name"] == label) & (cues["time"] >= start + .20)
                                                & (cues["time"] < end - .60), "time"] + .10)
                        predicted = [t for t in estimates[label] if start + .30 <= t < end - .50]
                        true_positive = matches(truth, predicted)
                        table[label] = {"truth": len(truth), "predicted": len(predicted), "matched": true_positive}
                        for key, value in table[label].items():
                            counters[str(channels)][f"{label}:{key}"] += value
                    variants[str(channels)] = {"counts": table, "seconds": end - start,
                                               "processing_seconds": perf_counter() - interval}
                by_posture.append({"posture": stage.name, "variants": variants})
        results[path.stem] = {"totals": {n: dict(count) for n, count in counters.items()}, "postures": by_posture}
        print(f"Meta DG: {path.name}, {len(by_posture)} Armhaltungen fertig", flush=True)
    if not results:
        raise ValueError("Keine offiziellen Prüfdaten gefunden.")
    aggregate_scores = {}
    for channels in ("16", "8"):
        overall = sum((Counter(user["totals"][channels]) for user in results.values()), Counter())
        summary = {}
        for label in labels:
            real, guess, tp = [overall[f"{label}:{k}"] for k in ("truth", "predicted", "matched")]
            summary[label] = {"true": real, "predicted": guess, "matched": tp,
                              "precision": tp / max(1, guess), "recall": tp / max(1, real),
                              "f1": 2 * tp / max(1, real + guess)}
        aggregate_scores[channels] = summary
    return {"reference": "Meta published checkpoint; official research test users; continuous research-band test",
            "matching_seconds": .175, "threshold": .50, "seconds_per_posture_cap": seconds,
            "input_8": "alternate physical channels then duplicate each; not retail placement",
            "aggregate": aggregate_scores, "users": results}


@torch.no_grad()
def qwerty_embeddings(network, trials):
    results = []
    for i in range(0, len(trials), 12):
        batch = torch.from_numpy(np.stack([adapt_wrist(t.samples, 2048, True) for t in trials[i:i + 12]]))
        emb = network(batch)
        vector = torch.cat((emb.mean(dim=0), emb.amax(dim=0)), dim=1)
        results.append(vector.numpy())
    return np.concatenate(results)


def probe_estimator():
    return make_pipeline(StandardScaler(), LogisticRegression(C=.018, class_weight="balanced",
                                                               max_iter=500, random_state=SEED))


def fit_probe(vectors, trials):
    groups = np.asarray([t.group for t in trials])
    truth = np.asarray([THREE.index(t.label) for t in trials])
    predictions = np.full(len(trials), -1)
    for group in np.unique(groups):
        test = groups == group
        estimator = probe_estimator()
        estimator.fit(vectors[~test], truth[~test])
        predictions[test] = estimator.predict(vectors[test])
    return {"source": "historical user Beat windows", "labels": THREE, "n": len(trials),
            "groups": len(set(groups)), "results": aggregate(truth, predictions, groups, THREE)}


def qwerty_probe(reference, beat):
    network = Backbone(reference / "reference")
    network.load_published(reference / "generic.ckpt")
    network.eval()
    trials = [t for t in local_trials(beat) if t.label in THREE]
    vectors = qwerty_embeddings(network, trials)
    return {"reference": "Published emg2qwerty frozen backbone with learned gesture probe",
            "adapter": "8 measured channels doubled to 16, other wrist zero-padded, 2 kHz interpolation",
            **fit_probe(vectors, trials)}


@torch.no_grad()
def meta_retail_probe(folder, beat):
    network = published_meta(folder)
    trials = [t for t in local_trials(beat) if t.label in THREE]
    vectors = []
    for i in range(0, len(trials), 12):
        x = torch.from_numpy(np.stack([adapt_wrist(t.samples, 2048, True)[:, 16:] for t in trials[i:i + 12]]))
        x = x.transpose(1, 2)[:, :, 720:-720]
        x = network.conv_layer(network.compression(x)).relu()
        x = network.post_conv_layer_norm(x.transpose(1, 2))
        x, _ = network.lstm(x)
        x = network.post_lstm_layer_norm(x)[:, -64:, :]
        vectors.append(torch.cat((x.mean(dim=1), x.amax(dim=1)), dim=1).numpy())
    return {"reference": "Published Meta Discrete Gestures frozen encoder with learned gesture probe",
            "adapter": "8 measured channels doubled to 16, 2 kHz interpolation and per-window ADC normalization",
            **fit_probe(np.concatenate(vectors), trials)}


@torch.no_grad()
def pose_probe(model_id, beat):
    from braindecode.models import VEMG2Pose

    network = VEMG2Pose.from_pretrained(model_id).eval()
    trials = [t for t in local_trials(beat) if t.label in THREE]
    features, angles = [], []
    for i in range(0, len(trials), 12):
        x = torch.from_numpy(np.stack([adapt_wrist(t.samples, 2048, True)[:, 16:] for t in trials[i:i + 12]]))
        x = x.transpose(1, 2)
        encoded = network.encoder(x)
        pose = network(x)
        features.append(torch.cat((encoded.mean(dim=2), encoded.amax(dim=2)), dim=1).numpy())
        angles.append(torch.cat((pose.mean(dim=2), pose.amax(dim=2), pose.amin(dim=2)), dim=1).numpy())
    return {"reference": "Published VEMG2Pose weights rehosted by Braindecode",
            "adapter": "8 measured channels doubled to 16 and interpolated to 2 kHz; no pose ground truth",
            "features": fit_probe(np.concatenate(features), trials),
            "angles": fit_probe(np.concatenate(angles), trials)}


@torch.no_grad()
def original_pose_probes(folder, beat):
    from collections import defaultdict
    from typing import Any
    from omegaconf import OmegaConf
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.dictconfig import DictConfig
    from omegaconf.listconfig import ListConfig
    from omegaconf.nodes import AnyNode

    spec = importlib.util.spec_from_file_location("published_emg_pose_networks", folder / "emg2pose_networks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trusted_types = {name: getattr(module, name) for name in (
        "NeuroPose", "EncoderBlock", "ResidualBlock", "DecoderBlock", "TdsNetwork", "TdsStage",
        "Conv1dBlock", "TDSConvEncoder", "BatchNorm1d", "Permute")}

    def network_config(value):
        if isinstance(value, list):
            return [network_config(x) for x in value]
        if isinstance(value, dict):
            kind = trusted_types[value["_target_"].removeprefix("emg2pose.networks.")]
            return kind(**{k: network_config(v) for k, v in value.items() if k != "_target_"})
        return value

    results = {}
    trials = [t for t in local_trials(beat) if t.label in THREE]
    for kind in ("regression_neuropose", "regression_emg2pose", "tracking_vemg2pose"):
        with torch.serialization.safe_globals([defaultdict, Any, ContainerMetadata, Metadata,
                                               DictConfig, ListConfig, AnyNode, dict, list, int]):
            state = torch.load(folder / f"{kind}.ckpt", map_location="cpu", weights_only=True)
        config = state["hyper_parameters"]["network_conf"]["network"]
        model = network_config(OmegaConf.to_container(config, resolve=True)).eval()
        prefix = "model.network."
        model.load_state_dict({k.removeprefix(prefix): v for k, v in state["state_dict"].items() if k.startswith(prefix)})
        features, angles = [], []
        for offset in range(0, len(trials), 6):
            x = torch.from_numpy(np.stack([adapt_wrist(t.samples, 2048, True)[:, 16:] for t in trials[offset:offset + 6]]))
            x = x.transpose(1, 2)
            if kind == "regression_neuropose":
                embedded = model.network[:8](x[:, None].swapaxes(-1, -2)).flatten(2)
                pose = model(x)
                angles.append(torch.cat((pose.mean(dim=2), pose.amax(dim=2), pose.amin(dim=2)), dim=1).numpy())
            else:
                embedded = model(x)
            features.append(torch.cat((embedded.mean(dim=2), embedded.amax(dim=2)), dim=1).numpy())
        results[kind] = {"features": fit_probe(np.concatenate(features), trials)}
        if angles:
            results[kind]["angles"] = fit_probe(np.concatenate(angles), trials)
        print(kind, results[kind]["features"]["results"]["accuracy"], flush=True)
    return {"reference": "Original emg2pose checkpoints, encoder probe with separate retail folds",
            "adapter": "8 measured channels doubled to 16 and interpolated to 2 kHz", "models": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--meta", type=Path)
    source.add_argument("--qwerty", type=Path)
    source.add_argument("--pose")
    source.add_argument("--pose-original", type=Path)
    source.add_argument("--meta-retail", type=Path)
    parser.add_argument("--beat", type=Path)
    parser.add_argument("--seconds", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.meta is not None:
        result = public_meta(args.meta, args.seconds)
    else:
        if args.beat is None:
            parser.error("Die Retail-Vergleiche benötigen --beat")
        if args.meta_retail:
            result = meta_retail_probe(args.meta_retail, args.beat)
        elif args.pose:
            result = pose_probe(args.pose, args.beat)
        elif args.pose_original:
            result = original_pose_probes(args.pose_original, args.beat)
        else:
            result = qwerty_probe(args.qwerty, args.beat)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
