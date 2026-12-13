"""Fit eight-channel, causal hand-pose detectors on subject-held-out emg2pose data."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.hand_pose import POSES


WINDOW = 5


def pose_candidates(joints):
    _, _, c, d, thumb, spread = joints.T
    tight = joints[:, :4] > .47
    straight = joints[:, :4] < .29
    earlier = np.concatenate((joints[:2], joints[:-2]))
    delta = joints[:, :4] - earlier[:, :4]
    middle_release = delta[:, 1] < -.29
    pinky_closed = (earlier[:, 3] < .35) & (d > .45) & (delta[:, 3] > .19)
    ring_closed = (earlier[:, 2] < .35) & (c > .45) & (delta[:, 2] > .19)
    other_delta = np.abs(delta)
    wiggle = (other_delta > .15).sum(axis=1) >= 2
    local_wiggle = np.convolve(wiggle, np.ones(WINDOW, dtype=int), mode="full")[:len(wiggle)] >= 3
    signed = delta.mean(axis=1)
    return np.stack((
        straight[:, 0] & tight[:, 1:].all(axis=1),
        straight[:, :2].all(axis=1) & tight[:, 2:].all(axis=1) & (spread > .14),
        tight.sum(axis=1) >= 4,
        straight.all(axis=1) & (thumb < .48),
        straight[:, 3] & tight[:, :3].all(axis=1),
        straight[:, 2:].all(axis=1) & tight[:, :2].all(axis=1),
        straight[:, 1:].all(axis=1) & tight[:, 0],
        pinky_closed & (other_delta[:, :3] < .24).all(axis=1),
        ring_closed & (other_delta[:, [0, 1, 3]] < .24).all(axis=1),
        middle_release & (other_delta[:, [0, 2, 3]] < .23).all(axis=1),
        local_wiggle,
        (signed > .21) & ((delta > .18).sum(axis=1) >= 3),
        (signed < -.21) & ((delta < -.18).sum(axis=1) >= 3),
    ), axis=1)


def restrict_stages(labels, stage):
    labels[:, 7:9] &= stage.startswith("FingerPinches")
    labels[:, 9] &= stage.startswith("IndividualFinger")
    labels[:, 10] &= stage.startswith("Counting") or "Wiggling" in stage
    return labels


def pose_labels(joints, stage):
    return restrict_stages(pose_candidates(joints), stage).astype(np.float32)


def training_labels(joints, stage, policy):
    candidates = pose_candidates(joints)
    labels = restrict_stages(candidates.copy(), stage)
    confidence = np.ones((len(joints), 4), dtype=np.float16)
    if policy == "strict":
        return labels, confidence
    # Pinch sequences that also include thumb swipes and rotations give
    # weaker positive evidence than the dedicated finger-pinch stage.
    if "AllFingerPinches" in stage:
        labels[:, 7:9] = candidates[:, 7:9]
        confidence[:, :2][candidates[:, 7:9]] = .55
    # An unprompted movement with the right kinematics has unknown intent.
    # Purposeful lookalikes elsewhere (for example during counting) remain hard negatives.
    if stage in ("unconstrained", "FingerFreeform", "OneHandedFreeStyle", "TwoHandedFreeStyle"):
        ambiguous = candidates[:, 7:11] & ~labels[:, 7:11]
        confidence[ambiguous] = .15
    return labels, confidence


def subject_split(subject):
    group = int.from_bytes(hashlib.blake2s(subject.encode(), digest_size=2).digest(), "big") % 10
    return "test" if group < 2 else "validation" if group < 4 else "train"


def data(folder):
    sets = {split: [] for split in ("train", "validation", "test")}
    for path in sorted(folder.glob("*.npz")):
        stage, subject = path.stem.split("--")
        subset = subject_split(subject)
        with np.load(path, allow_pickle=False) as archive:
            values = archive["emg"]
            n = len(values)
            if n < WINDOW:
                continue
            labels = pose_labels(archive["joints"], stage)[WINDOW-1:]
            valid = np.convolve(archive["invalid"].astype(int), np.ones(WINDOW, dtype=int), mode="valid") == 0
        # Alternate electrode subsets of the 16-channel research device.
        # Test users only use one fixed layout, and nobody crosses splits.
        for side in range(2 if subset == "train" else 1):
            channels = values[..., side::2]
            floor = np.quantile(channels, .20, axis=0).astype(np.float32)
            channels = np.clip(channels - floor, -1.5, 2.8)
            frames = np.lib.stride_tricks.sliding_window_view(channels, WINDOW, axis=0)
            features = frames.transpose(0, 3, 1, 2).reshape(-1, WINDOW * 16)
            sets[subset].append((subject, stage, features[valid], labels[valid]))
    return sets


def flatten(groups):
    x = np.concatenate([g[2] for g in groups])
    y = np.concatenate([g[3] for g in groups])
    return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def report(model, pair, thresholds=None):
    model.eval()
    x, y = pair
    with torch.no_grad():
        prediction = torch.cat([model(piece).sigmoid() for piece in x.split(4096)])
    practice = None
    if thresholds is None:
        thresholds = []
        practice = []
        for column, truth in zip(prediction.T, y.T):
            choice = None
            possible = [(0., 1.01)]
            for value in (.43, .48, .54, .62, .68, .74, .80, .86, .90, .95, .97, .99):
                pred = column >= value
                hits = int((pred & (truth > 0)).sum())
                fp = int(pred.sum()) - hits
                possible.append((1.25 * hits / max(.25 * int(truth.sum()) + hits + fp, 1), value))
                if choice is None and hits / max(hits + fp, 1) >= .78 and hits >= 5:
                    choice = value
            # With an unsupported operating point the classifier abstains.
            thresholds.append(choice if choice is not None else 1.01)
            practice.append(max(possible)[1])
    metrics = {}
    for label, column, truth, threshold in zip(POSES, prediction.T, y.T, thresholds):
        chosen = column >= threshold
        hits = int((chosen & (truth > 0)).sum())
        metrics[label] = {"hit": hits, "positive": int(truth.sum()), "false": int(chosen.sum()) - hits,
                          "threshold": threshold}
    return thresholds, metrics, practice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=22)
    args = parser.parse_args()
    torch.manual_seed(281)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    sets = data(args.features)
    splits = {name: {"people": len({g[0] for g in rows}), "recordings": len({g[:2] for g in rows})}
              for name, rows in sets.items()}
    if min(row["people"] for row in splits.values()) < 2:
        raise ValueError(f"Too few independent subjects: {splits}")
    training = flatten(sets["train"])
    validation = flatten(sets["validation"])
    testing = flatten(sets["test"])
    x, y = training
    model = nn.Sequential(nn.Linear(WINDOW * 16, 96), nn.ReLU(), nn.Linear(96, 64),
                          nn.ReLU(), nn.Linear(64, len(POSES)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00016)
    pos = y.sum(axis=0).clamp(min=1)
    class_weight = (len(y) / pos).sqrt().clamp(1, 12)
    print("Subjects and recordings:", splits, flush=True)
    print("Training positives:", dict(zip(POSES, y.sum(0).to(torch.int).tolist())), flush=True)
    best = None
    for e in range(1, args.epochs + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(1024):
            values = x[ids].reshape(-1, WINDOW, 2, 8)
            shift = torch.randint(-1, 2, (len(values), 1, 1, 1))
            channel = ((torch.arange(8) + shift) % 8).expand_as(values)
            values = values.gather(-1, channel)
            values += torch.randn(len(values), 1, 2, 8) * .075
            values += torch.randn(len(values), 1, 1, 1) * .13
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(values.flatten(1)), y[ids], pos_weight=class_weight)
            loss.backward()
            optimizer.step()
        schedule.step()
        if e % 2 == 0 or e == args.epochs:
            thresholds, scores, practice = report(model, validation)
            _, diagnostic, _ = report(model, validation, practice)
            merit = (sum(row["hit"] / max(1, row["positive"]) for row in scores.values())
                     + .33 * sum(1.25 * row["hit"] / max(.25 * row["positive"] + row["hit"] + row["false"], 1)
                                 for row in diagnostic.values()))
            print(f"Epoch {e}: sum of validation recalls at calibrated precision {merit:.3f}", flush=True)
            if best is None or merit > best[0]:
                best = (merit, e, thresholds, practice, scores,
                        {k: v.detach().clone() for k, v in model.state_dict().items()})
    _, epoch, thresholds, practice, validation_metrics, state = best
    model.load_state_dict(state)
    _, metrics, _ = report(model, testing, thresholds)
    _, diagnostic, _ = report(model, testing, practice)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("wb") as stream:
        np.savez(stream, poses=POSES, thresholds=np.asarray(thresholds, dtype=np.float32),
                 **{"practice-thresholds": np.asarray(practice, dtype=np.float32)},
                 **{k: v.numpy() for k, v in state.items()})
    metrics = {"splits": splits, "chosen_epoch": epoch, "train_windows": len(x),
               "validation": validation_metrics, "held_out": metrics, "practice": diagnostic,
               "labels": "mocap-derived proxies"}
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
