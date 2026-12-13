"""Probe published frozen TinyMyo encoders on measured Pocket windows."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from safetensors.torch import load_file
from scipy import signal
from threadpoolctl import threadpool_limits
import torch

from . import signal as band_signal
from .pocket_bench import SEED, THREE, Trial, local_trials, summary_features
from .pocket_continuous import dossiers
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, LIVE_MINIMUM_GAP
from .pocket_events import events, fit as fit_event, logits as event_logits, prepare, score
from .pocket_public import fit_probe, probe_estimator
from .pocket_signal import MIN_SAMPLES, temporal_features


MODEL_NAMES = ("TinyMyo", "TinyissimoMyo")
INPUT_SAMPLES = 460


def load_encoder(root, name, pretrained):
    from models.TinyMyo import TinyMyo

    configuration = json.loads((root / (name + ".json")).read_text(encoding="utf-8"))
    configuration.pop("_target_")
    configuration.update(img_size=INPUT_SAMPLES, in_chans=8)
    torch.manual_seed(SEED)
    encoder = TinyMyo(**configuration)
    if pretrained:
        weights = load_file(root / (name + ".safetensors"), device="cpu")
        encoder.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()}, strict=True)
    encoder.model_head = torch.nn.Identity()
    return encoder.eval()


def inputs(trials):
    raw = np.stack([trial.samples.T for trial in trials]).astype(np.float32)
    filtered = signal.resample_poly(raw - raw.mean(axis=-1, keepdims=True), 125, 128, axis=-1)
    passband = signal.butter(4, (20, 450), btype="bandpass", fs=2000, output="sos")
    notch = signal.tf2sos(*signal.iirnotch(50, 30, fs=2000))
    filtered = signal.sosfiltfilt(np.concatenate((passband, notch)), filtered, axis=-1)
    edge = (filtered.shape[-1] - INPUT_SAMPLES) // 2
    valid = filtered[..., edge:edge + INPUT_SAMPLES]
    minimum = valid.min(axis=-1, keepdims=True)
    scaled = 2 * (valid - minimum) / np.maximum(valid.max(axis=-1, keepdims=True) - minimum, 1e-8) - 1
    return torch.from_numpy(scaled.astype(np.float32))


@torch.inference_mode()
def encode(model, data):
    rows = []
    for batch in data.split(16):
        patches = model(batch).reshape(len(batch), batch.shape[1], INPUT_SAMPLES // model.patch_size, model.embed_dim)
        rows.append(torch.cat((patches.mean(dim=2), patches.amax(dim=2)), dim=-1).flatten(start_dim=1).numpy())
    return np.concatenate(rows)


def evaluate(root, beat, capture):
    sys.path[:0] = [str(root / "BioFoundation"), str(root / "deps")]
    trials = [trial for trial in local_trials(beat) if trial.label in THREE]
    session_to_archive = {doc["session_id"]: path.name for path, doc, _, _ in dossiers(beat, capture)}
    included = [i for i, row in enumerate(trials) if row.group in session_to_archive]
    archive_trials = [replace(trials[i], group=session_to_archive[trials[i].group]) for i in included]
    if len({trial.group for trial in archive_trials}) < 2:
        raise ValueError("Für den Rohmitschnittvergleich fehlen ausgerichtete Aufnahmedaten.")

    def compare(vectors):
        return {"held_round": fit_probe(vectors, trials), "held_archive": fit_probe(vectors[included], archive_trials)}

    data = inputs(trials)
    moments = summary_features(np.stack([temporal_features(trial.samples) for trial in trials]))
    results = {"local_envelope_linear": compare(moments)}
    for name in MODEL_NAMES:
        for pretrained in (True, False):
            tag = name if pretrained else name + "_random"
            model = load_encoder(root, name, pretrained)
            started = perf_counter()
            vectors = encode(model, data)
            seconds = perf_counter() - started
            results[tag] = {**compare(vectors), "encoder_seconds": seconds, "windows_per_second": len(trials) / seconds}
            print(tag, {split: row["results"]["accuracy"] for split, row in results[tag].items()
                        if split.startswith("held")}, flush=True)
    checkpoints = {name: hashlib.sha256((root / (name + ".safetensors")).read_bytes()).hexdigest() for name in MODEL_NAMES}
    return {"protocol": "Same real cropped Pocket samples. Frozen published encoders with separately fitted linear probes; "
                        "left-out entire rounds and, more strictly, entire raw captures. Random frozen encoder controls. "
                        "Segment labels are known; no continuous contact detection or pocket-posture measurement.",
            "adapter": "2048->2000 Hz; bandpass 20–450 Hz and 50 Hz notch; 460 centred samples; per-channel min/max to [-1,1]; "
                       "actual eight channels; per-channel temporal mean and max pooled embeddings.",
            "checkpoints_sha256": checkpoints, "results": results}


def confirmation(encoder, probe, sequence, detected):
    proposed = []
    windows = []
    for event in detected:
        offset = (event[0] - 4) * band_signal.HOP
        if 0 <= offset <= len(sequence.raw) - MIN_SAMPLES:
            windows.append(Trial("", "", sequence.raw[offset:offset + MIN_SAMPLES]))
            proposed.append(event)
    if not windows:
        return []
    probabilities = probe.predict_proba(encode(encoder, inputs(windows)))
    confirmed = []
    for event, confidence in zip(proposed, probabilities, strict=True):
        rank = THREE.index(event[1])
        if rank == confidence.argmax() and confidence[rank] >= .60:
            confirmed.append(event)
    return confirmed


def evaluate_continuous(root, beat, capture):
    sys.path[:0] = [str(root / "BioFoundation"), str(root / "deps")]
    encoder = load_encoder(root, "TinyissimoMyo", True)
    sessions = []
    for path, doc, start, end in dossiers(beat, capture):
        try:
            sessions.append(prepare(path, doc, start, end))
        except band_signal.SignalError:
            continue
    by_round = {row.ident: row.capture for row in sessions}
    archives = sorted({row.capture for row in sessions})
    if len(archives) < 2:
        raise ValueError("Für den Kontinuierlichkeitsvergleich fehlen unabhängige Rohmitschnitte.")
    trials = [trial for trial in local_trials(beat) if trial.label in THREE and trial.group in by_round]
    vectors = encode(encoder, inputs(trials))
    labels = [THREE.index(row.label) for row in trials]
    totals = {"local_event": Counter(), "tinyissimo_confirmation": Counter()}
    split = {}
    for fold, held in enumerate(archives):
        train = [row for row in sessions if row.capture != held]
        selected = [i for i, row in enumerate(trials) if by_round[row.group] != held]
        gate = fit_event(train, SEED + fold)
        checker = probe_estimator().fit(vectors[selected], np.asarray(labels)[selected])
        counts = {name: Counter() for name in totals}
        seen = 0
        for session in (row for row in sessions if row.capture == held):
            for sequence in session.sequences:
                predicted = event_logits(gate, sequence.signals)
                found = list(events(predicted, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=LIVE_MINIMUM_GAP))
                filtered = confirmation(encoder, checker, sequence, found)
                seen += len(found)
                counts["local_event"].update(score(sequence, found))
                counts["tinyissimo_confirmation"].update(score(sequence, filtered))
        split[held] = {"unfiltered_proposals": seen, "scores": counts}
        for name, result in counts.items():
            totals[name].update(result)
        print(held, split[held], flush=True)
    return {"protocol": "Same continuous archives, entire capture left out for both stages. A local causal TCN proposes "
                        "contacts. A frozen TinyissimoMyo with a linear probe can confirm a matching contact at 0.60 or more. "
                        "The confirmation window starts 62.5 ms before the proposal and ends 172 ms after it. "
                        "The confirmation analysis requires future samples and is an offline benchmark.",
            "archives": split, "total": totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--continuous", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        benchmark = evaluate_continuous if args.continuous else evaluate
        report = benchmark(args.root, args.beat, args.capture)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
