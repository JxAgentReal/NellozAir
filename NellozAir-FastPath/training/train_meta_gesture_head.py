"""Fit a gesture head to frozen VEMG2Pose outputs without test-subject overlap."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark_meta_pose import (CHECKSUM, FINGER_BIN, WINDOW, decode, decode_causal, interpolated_electrodes,
                                 load_reference, roster)
from emg2pose_data import read_bdf, targets
from train_hand_generalized import macro_ap, results, thresholds_for
from train_hand_pose import pose_labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gesture_replay_metrics import GestureEventMetrics
from nelloz.hand_pose import POSES


CONTEXT = 7
EPOCHS = 12


def validation_roster(archive):
    with (archive / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    with (archive / "participants.tsv").open(newline="", encoding="utf-8") as file:
        names = {row["original_user"]: row["participant_id"] for row in csv.DictReader(file, delimiter="\t")}
    validation = {row["user"] for row in rows if row["split"] == "val"}
    training = {row["user"] for row in rows if row["split"] == "train"}
    if validation & training or len(validation) != 15:
        raise ValueError("Unexpected overlap in the Meta validation roster")
    return {names[user] for user in validation}


def features(model, path):
    emg, truth = read_bdf(path)
    return features_from_samples(model, emg, truth, path.stem.split("--")[0])


def features_from_samples(model, emg, truth, stage, *, causal=False, stepper=None):
    if len(emg) < model.left_context + CONTEXT * FINGER_BIN:
        return []
    stride = ((WINDOW - model.left_context) // FINGER_BIN) * FINGER_BIN
    if causal:
        stride -= (CONTEXT - 1) * FINGER_BIN
    width = min(len(emg), WINDOW)
    starts = list(range(0, len(emg) - width + 1, stride))
    if len(emg) - width - starts[-1] >= FINGER_BIN:
        starts.append(len(emg) - width)
    limit = (width - model.left_context) // FINGER_BIN * FINGER_BIN
    bins = limit // FINGER_BIN
    endpoints = np.arange(CONTEXT - 1, bins) * FINGER_BIN
    invalid = (np.max(np.abs(truth), axis=-1) < 2e-5) | ~np.isfinite(truth).all(axis=-1)
    history = np.ones(CONTEXT, dtype=int)
    prepared = []
    next_frame = 0
    for chunk_start in range(0, len(starts), 8):
        selected = []
        for at in starts[chunk_start:chunk_start + 8]:
            begin = at + model.left_context
            invalid_bins = invalid[begin:begin + limit].reshape(bins, FINGER_BIN)
            valid = np.convolve((invalid_bins.mean(axis=1) <= .03).astype(int),
                                history, mode="valid") == CONTEXT
            frame = begin + endpoints
            valid &= frame >= next_frame
            next_frame = begin + limit
            if valid.any():
                selected.append((at, begin, valid, frame))
        if not selected:
            continue
        inputs = np.stack([emg[at:at + width] for at, _, _, _ in selected])
        channels = interpolated_electrodes(inputs)
        predicted = decode_causal(model, channels, stepper=stepper) if causal else decode(model, channels)
        for (_, begin, valid, frame), angles in zip(selected, predicted, strict=True):
            observed = truth[begin:begin + limit].reshape(bins, FINGER_BIN, 20)
            estimated = np.median(angles[:limit].reshape(bins, FINGER_BIN, 20), axis=1)
            raw = np.lib.stride_tricks.sliding_window_view(estimated, CONTEXT, axis=0).transpose(0, 2, 1)
            true = pose_labels(targets(np.median(np.nan_to_num(observed), axis=1)), stage)[CONTEXT - 1:]
            heuristic = pose_labels(targets(estimated), stage)[CONTEXT - 1:]
            prepared.append((raw[valid], true[valid], heuristic[valid], frame[valid]))
    return prepared


def save_features(destination, rows):
    matrices = tuple(np.concatenate(part) for part in zip(*rows)) if rows else (
        np.empty((0, CONTEXT, 20)), np.empty((0, len(POSES))), np.empty((0, len(POSES))),
        np.empty(0, dtype=np.int64))
    temp = destination.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez(stream, angles=matrices[0].astype(np.float16), truth=matrices[1].astype(bool),
                 heuristic=matrices[2].astype(bool), frame=matrices[3])
    temp.replace(destination)


def cache(teacher, recordings, destination, *, causal=False):
    destination.mkdir(parents=True, exist_ok=True)
    model = stepper = None
    files = sorted(recordings.glob("*.bdf"))
    for index, path in enumerate(files, 1):
        target = destination / (path.stem + ".npz")
        if not target.is_file():
            if model is None:
                model = load_reference(teacher)
                if causal:
                    from benchmark_meta_pose import PackedLstm

                    stepper = PackedLstm(model.decoder)
            emg, truth = read_bdf(path)
            save_features(target, features_from_samples(model, emg, truth, path.stem.split("--")[0],
                                                        causal=causal, stepper=stepper))
        if index % 20 == 0 or index == len(files):
            print(f"Meta-Vorhersagen für {index}/{len(files)} Aufnahmen gespeichert.", flush=True)


class GestureHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear((2 * CONTEXT - 1) * 20, 112), nn.LayerNorm(112), nn.GELU(),
                                     nn.Dropout(.10), nn.Linear(112, 64), nn.GELU(), nn.Linear(64, len(POSES)))

    def forward(self, angles):
        difference = angles.diff(dim=-2)
        return self.encoder(torch.cat((angles.flatten(1), difference.flatten(1)), dim=-1))


def load_split(archive, prepared):
    test = roster(archive)
    validation = validation_roster(archive)
    if test & validation:
        raise ValueError("The selection and blind-test rosters overlap")
    groups = {name: [] for name in ("train", "validation", "test")}
    counts = Counter()
    people = {name: set() for name in groups}
    test_files = []
    for path in sorted(prepared.glob("*.npz")):
        _, person = path.stem.split("--")
        group = "test" if person in test else "validation" if person in validation else "train"
        with np.load(path, allow_pickle=False) as pack:
            data = [pack[name] for name in ("angles", "truth", "heuristic")]
        if len(data[0]):
            groups[group].append(data)
            counts[group] += 1
            people[group].add(person)
            if group == "test":
                test_files.append(path)
    missing_validation = validation - people["validation"]
    missing_test = test - people["test"]
    if missing_validation or missing_test:
        raise ValueError(f"No valid labeled windows for validation participants {sorted(missing_validation)} "
                         f"or test participants {sorted(missing_test)}")
    summary = {k: {"people": len(people[k]), "recordings": counts[k],
                   "windows": sum(len(r[0]) for r in groups[k])} for k in groups}
    folds = {k: tuple(torch.from_numpy(np.concatenate(a)) for a in zip(*groups[k])) for k in groups}
    return folds, summary, test_files


@torch.inference_mode()
def probabilities(model, data):
    model.eval()
    return torch.cat([model(x.float()).sigmoid() for x in data.split(4096)]).numpy()


def fit(archive, prepared, output, *, causal=False):
    folds, splits, test_files = load_split(archive, prepared)
    print("Offizielle Personengruppen:", splits, flush=True)
    angles, targets, _ = folds["train"]
    model = GestureHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    weights = (len(targets) / targets.sum(dim=0).clamp(min=1)).pow(.40).clamp(1, 18)
    best = None
    validation_x, validation_y, _ = folds["validation"]
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids in torch.randperm(len(angles)).split(1024):
            batch = angles[ids].float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch + torch.randn_like(batch) * .025)
            loss = F.binary_cross_entropy_with_logits(logits, targets[ids].float(), pos_weight=weights)
            loss.backward()
            optimizer.step()
        predicted = probabilities(model, validation_x)
        limits, _ = thresholds_for(predicted, validation_y.numpy())
        m_ap = macro_ap(results(predicted, validation_y.numpy(), limits))
        if best is None or m_ap > best[0]:
            best = (m_ap, epoch, limits, {name: value.detach().clone() for name, value in model.state_dict().items()})
        print(f"Epoche {epoch}/{EPOCHS} | Validierung mAP {m_ap:.4f}", flush=True)
    m_ap, epoch, limits, state = best
    model.load_state_dict(state)
    test_x, test_y, heuristic = folds["test"]
    expected = test_y.numpy()
    predictions = probabilities(model, test_x)
    fitted = results(predictions, expected, limits)
    baseline = {}
    for i, pose in enumerate(POSES):
        predicted = heuristic[:, i].numpy()
        truth = expected[:, i]
        baseline[pose] = {"hit": int((predicted & truth).sum()), "false": int((predicted & ~truth).sum()),
                          "positive": int(truth.sum())}
    replay = GestureEventMetrics(np.full(len(POSES), .5), limits)
    offset = 0
    for path in test_files:
        with np.load(path, allow_pickle=False) as pack:
            frames = pack["frame"] // FINGER_BIN
        span = slice(offset, offset + len(frames))
        replay.update(frames, expected[span], heuristic[span].numpy(), predictions[span])
        offset += len(frames)
    with output.with_suffix(".npz").open("wb") as stream:
        np.savez(stream, thresholds=np.asarray(limits, dtype=np.float32), poses=POSES,
                 **{name: value.numpy() for name, value in state.items()})
    report = {"teacher_sha256": CHECKSUM, "tested_layout": "8 measured channels, 8 interpolated",
              "folds": splits, "selected_epoch": epoch, "validation_macro_ap": m_ap,
              "prefix_only": causal,
              "test_macro_ap": macro_ap(fitted), "fixed_rules": baseline, "learned_head": fitted,
              "gesture_events": replay.report()}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Blindtest mAP: {report['test_macro_ap']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--causal", action="store_true", help="Train on prefix-only Meta predictions")
    args = parser.parse_args()
    torch.manual_seed(28104)
    torch.set_num_threads(4)
    namespace = "causal-windows-" if args.causal else "windows-"
    cache_dir = args.teacher / (namespace + CHECKSUM[:12])
    cache(args.teacher, args.recordings, cache_dir, causal=args.causal)
    fit(args.archive, cache_dir, args.output, causal=args.causal)


if __name__ == "__main__":
    main()
