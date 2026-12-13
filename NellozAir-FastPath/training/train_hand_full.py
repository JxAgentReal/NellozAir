"""Fit the FastPath hand profile across every usable window of the full emg2pose archive."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_hand_generalized import (CONTEXT, Network, TemporalNetwork, choose_blend, load_data, macro_ap, noisy,
                                    normalize, old_probabilities, predict, results, tensors,
                                    thresholds_for, windows, write_model)
from train_hand_pose import pose_labels, subject_split, training_labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gesture_replay_metrics import ActivityCalibration, EventThresholdCalibration, GestureEventMetrics
from nelloz.hand_features import recent_activity
from nelloz.hand_pose import POSES


COUNT = len(POSES)
BATCH = 2048
SEED = 28103
FILES_PER_BLOCK = 64
CHECKPOINT_EVERY = 8
LEFT = "left"
RIGHT = "right"


def fields(path):
    stage, person, filename = path.stem.split("--", maxsplit=2)
    return stage, person, filename.rsplit("_", 1)[-1]


def non_instructed_wrist(metadata):
    if not metadata.is_file():
        return set()
    with metadata.open(encoding="utf-8-sig", newline="") as stream:
        return {row["filename"] for row in csv.DictReader(stream)
                if row["moving_hand"] in (LEFT, RIGHT) and row["moving_hand"] != row["side"]}


def motion_targets(joints, valid):
    curls = joints[:, :4]
    ends = np.flatnonzero(valid) + CONTEXT - 1
    current = curls[ends]
    short = (current - curls[ends - 2]) / .32
    long = (current - curls[ends - 5]) / .60
    return np.clip(np.concatenate((short, long), axis=1), -1, 1).astype(np.float16)


def rows(path, *, training, phase=0, causal=False, label_policy="stage-aware", include_motion=False):
    stage, _, hand = fields(path)
    with np.load(path, allow_pickle=False) as pack:
        emg = pack["emg"].astype(np.float32)
        joints = pack["joints"].astype(np.float32)
        invalid = pack["invalid"]
    if len(emg) < CONTEXT:
        return None
    finite = np.isfinite(emg).all(axis=(1, 2))
    invalid = invalid | ~finite
    valid = np.convolve(invalid.astype(int), np.ones(CONTEXT, dtype=int), mode="valid") == 0
    if causal:
        valid[:62] = False
    if not valid.any():
        return None
    # Alternate the two 8-of-16 layouts and normalize some passes from an
    # initial segment. The full held-out evaluation uses the canonical layout.
    offset = phase % 2
    left_or_right = emg[..., ::-1 if hand == LEFT else 1]
    signal = left_or_right[..., offset::2]
    reference = signal[:62][finite[:62]] if causal or (training and phase % 4 >= 2) else signal[finite]
    if not len(reference):
        if causal:
            return None
        reference = signal[finite]
    x = windows(normalize(signal, reference), CONTEXT)[valid].astype(np.float16)
    if training:
        labels, confidence = training_labels(joints, stage, label_policy)
        q = joints[CONTEXT - 1:][valid].astype(np.float16)
        batch = (x, labels[CONTEXT - 1:][valid], q, confidence[CONTEXT - 1:][valid])
        return (*batch, motion_targets(joints, valid)) if include_motion else batch
    y = pose_labels(joints, stage)[CONTEXT - 1:][valid].astype(bool)
    low = signal[:, :2]
    legacy_input = np.clip(low - np.quantile(reference[:, :2], .20, axis=0).astype(np.float32), -1.5, 2.8)
    legacy = windows(legacy_input, 5)[CONTEXT - 5:][valid].reshape(-1, 80).astype(np.float16)
    return x, y, legacy, hand, np.flatnonzero(valid)


def epoch_blocks(files, epoch, start, label_policy, include_motion, non_instructed=None):
    order = np.random.default_rng([SEED, epoch]).permutation(len(files))
    for first in range(start * FILES_PER_BLOCK, len(order), FILES_PER_BLOCK):
        block = first // FILES_PER_BLOCK
        indices = order[first:first + FILES_PER_BLOCK]
        staging = []
        for i in indices:
            path = files[i]
            row = rows(path, training=True, phase=epoch - 1, label_policy=label_policy, include_motion=include_motion)
            if row is not None:
                if non_instructed is not None:
                    offside = path.stem.rsplit("--", 1)[-1] in non_instructed
                    row = (*row, np.full((len(row[0]), 1), offside, dtype=bool))
                staging.append(row)
        yield block, shuffled(staging, np.random.default_rng([SEED, epoch, block]))


def shuffled(staging, rng):
    if not staging:
        return
    packed = tuple(np.concatenate(part) for part in zip(*staging))
    ids = rng.permutation(len(packed[0]))
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        yield tuple(torch.from_numpy(part[batch]).float() for part in packed)


def profile(path):
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key].copy() for key in archive.files}
    model = (TemporalNetwork() if "temporal.weight" in values else Network()).eval()
    model.load_state_dict({key: torch.from_numpy(values[key]) for key in model.state_dict()})
    return model, values


def old_model(path):
    model = nn.Sequential(nn.Linear(80, 96), nn.ReLU(), nn.Linear(96, 64),
                          nn.ReLU(), nn.Linear(64, COUNT)).eval()
    with np.load(path, allow_pickle=False) as archive:
        model.load_state_dict({key: torch.from_numpy(archive[key].copy()) for key in model.state_dict()})
    return model


@torch.inference_mode()
def logits(model, matrix, spectral=True):
    output = []
    for batch in torch.from_numpy(matrix).split(4096):
        result = model(batch.float())
        output.append((result[0] if spectral else result).sigmoid().numpy())
    return np.concatenate(output)


def evaluate(files, model, prior, previous_net=None, *, causal=False, event_check=None, offside=()):
    outputs = []
    staging = []
    for path in files:
        found = rows(path, training=False, causal=causal)
        if found is not None:
            staging.append((*found, path.stem.rsplit("--", 1)[-1] in offside))
        if len(staging) == 64:
            outputs.append(score(staging, model, prior, previous_net, event_check))
            staging.clear()
    if staging:
        outputs.append(score(staging, model, prior, previous_net, event_check))
    if not outputs:
        raise ValueError("No validation data in split")
    return tuple(np.concatenate(part) for part in zip(*outputs))


def score(staging, model, prior, previous_net, event_check):
    x, y, old = (np.concatenate(part) for part in zip(*(row[:3] for row in staging)))
    right = np.repeat([row[3] == RIGHT for row in staging], [len(row[1]) for row in staging])
    prediction = logits(model, x)
    legacy = logits(prior, old, spectral=False)
    if previous_net is None:
        return prediction, legacy, y, right
    baseline = logits(previous_net, x)
    if event_check is not None:
        replay, before, after = event_check
        activity = recent_activity(x)
        cursor = 0
        for _, targets, _, _, frames, offside in staging:
            span = slice(cursor, cursor + len(frames))
            old = (1 - before) * legacy[span] + before * baseline[span]
            new = (1 - after) * legacy[span] + after * prediction[span]
            replay.update(frames, targets, old, new, offside=offside, activity=activity[span])
            cursor += len(frames)
    return prediction, legacy, y, right, baseline


def save_checkpoint(path, payload):
    tmp = path.with_suffix(".part")
    torch.save(payload, tmp)
    tmp.replace(path)


def training_key(records, previous, legacy, args, non_instructed):
    digest = hashlib.sha256()
    digest.update(f"{args.epochs}:{args.smoke}:{FILES_PER_BLOCK}:{BATCH}:{args.label_policy}\n".encode("ascii"))
    if args.motion_weight:
        digest.update(f"motion:{args.motion_weight}\n".encode("ascii"))
    if args.temporal:
        digest.update(b"temporal\n")
    if args.hard_negative_weight:
        digest.update(f"hard_negatives:{args.hard_negative_weight}\n".encode("ascii"))
        digest.update("\n".join(sorted(non_instructed)).encode("utf-8"))
    for path in records:
        digest.update((path.name + "\n").encode("utf-8"))
    digest.update(previous.read_bytes())
    digest.update(legacy.read_bytes())
    return digest.hexdigest()


def install(active, output, previous):
    if active.read_bytes() != previous.read_bytes():
        raise ValueError("The installed hand profile changed during training; the new report is available")
    backup = active.with_name("hand-pose-before-full.npz")
    if not backup.is_file():
        backup.write_bytes(previous.read_bytes())
    staged = active.with_suffix(".staged")
    staged.write_bytes(output.read_bytes())
    staged.replace(active)


def practice_release_checks(evaluations, replay):
    previous, candidate = replay.offside_commands
    return {
        "improves_window_metrics": all(key in evaluations and evaluations[key]["candidate_macro_ap"] >
                                       evaluations[key]["prior_macro_ap"]
                                       for key in ("right", "fixed", "right_four_second_lead_in")),
        "non_instructed_recordings_tested": replay.offside_recordings > 0,
        "no_increase_in_simulated_false_commands": all(
            count <= previous[action] for action, count in candidate.items()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("previous", type=Path)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("benchmark_spectral", type=Path)
    parser.add_argument("benchmark_original", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--label-policy", choices=("strict", "stage-aware"), default="stage-aware")
    parser.add_argument("--motion-weight", type=float, default=0.)
    parser.add_argument("--hard-negative-weight", type=float, default=0.)
    parser.add_argument("--temporal", action="store_true", help="Train the temporal residual encoder")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 <= args.motion_weight <= 1:
        parser.error("--motion-weight must be between 0 and 1")
    if not 0 <= args.hard_negative_weight <= 8:
        parser.error("--hard-negative-weight must be between 0 and 8")
    if args.temporal and not args.smoke:
        parser.error("--temporal requires a comparison run until the live decoder is verified")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    groups = {name: [] for name in ("train", "validation", "test")}
    records = sorted((args.archive / "features").glob("*.npz"))
    if not args.smoke:
        from emg2pose_archive import verify_feature_names

        coverage = json.loads((args.archive / "complete.json").read_text(encoding="utf-8"))
        if coverage["recordings"] != len(records) or len(records) != 25_253:
            raise ValueError("The full original archive must be available before fitting")
        verify_feature_names(args.archive, records)
    for path in records:
        _, subject, _ = fields(path)
        groups[subject_split(subject)].append(path)
    if not all(groups.values()):
        raise ValueError("Training, validation and test all require distinct participants")
    metadata = args.metadata or (args.archive / "metadata.csv")
    offside = non_instructed_wrist(metadata)
    if not args.smoke and not offside:
        raise ValueError("The original metadata is required for the non-instructed-wrist test")
    splits = {name: {"people": len({fields(path)[1] for path in files}), "recordings": len(files),
                     "hand": dict(Counter(fields(path)[2] for path in files)),
                     "stages": len({fields(path)[0] for path in files})}
              for name, files in groups.items()}
    print("Aufteilung:", splits, flush=True)

    model, base = profile(args.previous)
    previous, _ = profile(args.previous)
    prior = old_model(args.legacy)
    if args.temporal and not isinstance(model, TemporalNetwork):
        with torch.random.fork_rng(devices=[]):
            expanded = TemporalNetwork()
        expanded.load_state_dict(model.state_dict(), strict=False)
        model = expanded
    model.requires_grad_(True)
    parameters = list(model.parameters())
    motion = None
    if args.motion_weight:
        # Preserve the data/augmentation RNG so a run without the auxiliary
        # objective is an exactly paired comparison.
        with torch.random.fork_rng(devices=[]):
            motion = nn.Linear(model.angles.in_features, 8)
        parameters.extend(motion.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=.0006, weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00008)
    weights = torch.tensor([3, 5, 2, 2, 7, 11, 12, 14, 16, 16, 8, 7, 7], dtype=torch.float32)
    checkpoint = args.output.with_suffix(".pt")
    key = training_key(records, args.previous, args.legacy, args, offside)
    best = None
    start = 1
    block_offset = seen = 0
    epoch_scores = []
    if checkpoint.is_file():
        state = torch.load(checkpoint, weights_only=False)
        if state.get("training_key") != key:
            raise ValueError("Checkpoint does not match this archive, profiles or training settings")
        start, block_offset, seen = state["cursor"]
        model.load_state_dict(state["model"])
        if motion is not None:
            motion.load_state_dict(state["motion"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.random.set_rng_state(state["torch_rng"])
        best, epoch_scores = state["best"], state["history"]
        print(f"Trainingsfortsetzung ab Epoche {start}, {block_offset} gespeicherte Blöcke", flush=True)

    def persist(epoch, block, windows_seen):
        save_checkpoint(checkpoint, {"training_key": key, "cursor": (epoch, block, windows_seen),
                                     "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "motion": motion.state_dict() if motion is not None else None,
                                     "schedule": schedule.state_dict(), "torch_rng": torch.random.get_rng_state(),
                                     "best": best, "history": epoch_scores})

    train_data = groups["train"]
    hard_negatives = offside if args.hard_negative_weight else None
    known_offside = sum(path.stem.rsplit("--", 1)[-1] in offside for path in train_data)
    if hard_negatives is not None and not known_offside:
        raise ValueError("Hard-negative weighting requires recordings of the non-instructed wrist")
    block_count = (len(train_data) + FILES_PER_BLOCK - 1) // FILES_PER_BLOCK
    for epoch in range(start, args.epochs + 1):
        tick = monotonic()
        model.train()
        for block, batches in epoch_blocks(train_data, epoch, block_offset, args.label_policy,
                                           motion is not None, hard_negatives):
            for x, y, angles, confidence, *auxiliary in batches:
                optimizer.zero_grad(set_to_none=True)
                embedding = model.embed(noisy(x))
                estimate, joint = model.poses(embedding), model.angles(embedding)
                reliability = F.pad(confidence, (7, 2), value=1.)
                if hard_negatives is not None:
                    # Preserve kinematic positives. Increase the penalty only
                    # where the model currently confuses an annotated offside
                    # negative with a gesture.
                    mistaken_confidence = estimate.detach().sigmoid().square()
                    reliability = reliability * (1 + args.hard_negative_weight *
                                                 auxiliary[-1] * (1 - y) * mistaken_confidence)
                loss = (F.binary_cross_entropy_with_logits(estimate, y, weight=reliability, pos_weight=weights)
                        + .65 * F.smooth_l1_loss(joint.sigmoid(), angles, beta=.18))
                if motion is not None:
                    speed = auxiliary[0]
                    motion_loss = F.smooth_l1_loss(motion(embedding).tanh(), speed, beta=.15, reduction="none")
                    loss = loss + args.motion_weight * (motion_loss * (1 + .6 * speed.abs())).mean()
                loss.backward()
                optimizer.step()
                seen += len(x)
            completed = block + 1
            if completed % CHECKPOINT_EVERY == 0 or completed == block_count:
                persist(epoch, completed, seen)
            if completed % 32 == 0:
                print(f"Epoche {epoch}/{args.epochs} | {completed}/{block_count} Blöcke"
                      f" | {seen} Fenster", flush=True)
        model.eval()
        val, legacy, truth, right = evaluate(groups["validation"], model, prior, causal=True)
        considered = right if right.any() else np.ones(len(right), dtype=bool)
        blend = choose_blend(legacy[considered], val[considered], truth[considered])
        combined = (1 - blend) * legacy[considered] + blend * val[considered]
        thresholds, _ = thresholds_for(combined, truth[considered])
        merit = macro_ap(results(combined, truth[considered], thresholds))
        epoch_scores.append({"epoch": epoch, "train_windows": seen, "validation_macro_ap": merit})
        if best is None or merit > best["merit"]:
            best = {"epoch": epoch, "merit": merit, "blend": blend, "thresholds": thresholds,
                    "model": {key: value.detach().clone() for key, value in model.state_dict().items()}}
        schedule.step()
        persist(epoch + 1, 0, 0)
        print(f"Epoche {epoch}/{args.epochs} | {seen} Fenster | Validierung mAP {merit:.4f}"
              f" | {monotonic() - tick:.0f} Sekunden", flush=True)
        block_offset = seen = 0

    model.load_state_dict(best["model"])
    model.eval()
    blend = best["blend"]
    calibration = EventThresholdCalibration(best["thresholds"])
    calibration_files = [path for path in groups["validation"] if fields(path)[2] == RIGHT] or groups["validation"]
    evaluate(calibration_files, model, prior, previous, causal=True, offside=offside,
             event_check=(calibration, base["blend"], blend))
    thresholds, operating_points = calibration.select()
    validation_commands = GestureEventMetrics(best["thresholds"], thresholds)
    idle_validation = [path for path in calibration_files if path.stem.rsplit("--", 1)[-1] in offside]
    if idle_validation:
        evaluate(idle_validation, model, prior, model, causal=True, offside=offside,
                 event_check=(validation_commands, blend, blend))
    command_check = validation_commands.report()["non_instructed_wrist"]
    before_commands, after_commands = validation_commands.offside_commands
    thresholds_accepted = all(count <= before_commands[action] for action, count in after_commands.items())
    if not thresholds_accepted:
        thresholds = best["thresholds"]
    activity_calibration = ActivityCalibration(thresholds)
    if idle_validation:
        evaluate(calibration_files, model, prior, model, causal=True, offside=offside,
                 event_check=(activity_calibration, blend, blend))
    activity_minimum, activity_report = activity_calibration.select()
    new, legacy, labels, right, baseline = evaluate(groups["test"], model, prior, previous)
    combined = (1 - blend) * legacy + blend * new
    baseline = (1 - base["blend"]) * legacy + base["blend"] * baseline
    evaluations = {}

    def report_comparison(name, old, candidate, labels):
        before = results(old, labels, base["practice-thresholds"].tolist())
        after = results(candidate, labels, thresholds)
        evaluations[name] = {"windows": len(labels), "prior_macro_ap": macro_ap(before),
                             "candidate_macro_ap": macro_ap(after),
                             "prior": before, "candidate": after}

    report_comparison("full", baseline, combined, labels)
    if right.any():
        report_comparison("right", baseline[right], combined[right], labels[right])
    if (~right).any():
        report_comparison("left", baseline[~right], combined[~right], labels[~right])
    right_files = [path for path in groups["test"] if fields(path)[2] == RIGHT]
    replay = GestureEventMetrics(base["practice-thresholds"], thresholds, activity_minimum=activity_minimum)
    if right_files:
        new_causal, legacy_causal, y_causal, _, base_causal = evaluate(
            right_files, model, prior, previous, causal=True, offside=offside,
            event_check=(replay, base["blend"], blend))
        report_comparison("right_four_second_lead_in",
                          (1 - base["blend"]) * legacy_causal + base["blend"] * base_causal,
                          (1 - blend) * legacy_causal + blend * new_causal, y_causal)
    # Freeze the existing hand model's exact comparison cohort for continuity.
    fixed_rows = load_data(args.benchmark_spectral, args.benchmark_original)["original_test"]
    fixed_x, fixed_y, _ = tensors(fixed_rows)
    old_v1 = old_probabilities(args.legacy, fixed_rows)
    old_v2, _ = predict(previous, fixed_x)
    new_fixed, _ = predict(model, fixed_x)
    report_comparison("fixed", (1 - base["blend"]) * old_v1 + base["blend"] * old_v2,
                      (1 - blend) * old_v1 + blend * new_fixed, fixed_y.numpy())
    write_model(args.output, model, base["reference"], thresholds, blend, args.legacy,
                activity_minimum=activity_minimum)

    release_checks = practice_release_checks(evaluations, replay)
    install_ready = not args.smoke and all(release_checks.values())
    report = {"smoke": args.smoke, "splits": splits, "epochs": epoch_scores, "training_labels": args.label_policy,
              "motion_loss_weight": args.motion_weight,
              "hard_negative_weight": args.hard_negative_weight,
              "temporal_encoder": isinstance(model, TemporalNetwork),
              "training_non_instructed_recordings": known_offside,
              "selected_epoch": best["epoch"], "held_out": evaluations, "wins_on_fixed_and_right": install_ready,
              "practice_release_checks": release_checks,
              "commands_enabled": False, "held_out_gesture_events": replay.report(),
              "validation_event_calibration": {"per_pose": operating_points, "applied": thresholds_accepted,
                                               "non_instructed_command_check": command_check},
              "validation_activity_calibration": activity_report,
              "dataset": {"name": "emg2pose", "source": "https://github.com/facebookresearch/emg2pose",
                          "license": "CC-BY-NC-SA-4.0", "archive_recordings": len(records)}}
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Blindtest:", {key: {"vorher": row["prior_macro_ap"], "neu": row["candidate_macro_ap"]}
                         for key, row in evaluations.items()}, flush=True)


if __name__ == "__main__":
    main()
