"""Fit the causal Meta gesture head from the entire streamed emg2pose archive."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmark_meta_pose import CHECKSUM, FINGER_BIN, roster
from gesture_replay_metrics import (COUNT_POSES, THREE_COLUMN, EventThresholdCalibration,
                                    GestureEventMetrics, calibrate_three, counting_replay,
                                    counting_summary, gesture_quality)
from train_hand_full import non_instructed_wrist
from train_hand_generalized import macro_ap, results, thresholds_for
from train_meta_gesture_head import EPOCHS, GestureHead, probabilities, validation_roster
from nelloz.hand_pose import POSES


FILES_PER_BLOCK = 48
SEED = 28104
RECORDING_ORDER = "participant_round_robin"
GESTURE_BALANCE = "sqrt_negative_to_positive_weight_v1"
EPOCH_SELECTION = "validation_gesture_events_v1"


def catalog(archive, *, require_full=True):
    features = archive / "teacher-windows"
    files = sorted(features.glob("*.npz"))
    if require_full:
        from emg2pose_archive import verify_feature_names

        manifest = json.loads((archive / "complete.json").read_text(encoding="utf-8"))
        spectral = {path.name for path in (archive / "features").glob("*.npz")}
        if manifest["recordings"] != 25_253 or len(files) != 25_253 or {p.name for p in files} != spectral:
            raise ValueError("The Meta and spectral feature caches must cover all 25,253 original recordings")
        verify_feature_names(archive, files)
    test, validation = roster(archive), validation_roster(archive)
    if test & validation:
        raise ValueError("The official calibration and test people overlap")
    if not files:
        raise ValueError("No causal Meta feature cache")
    offside = non_instructed_wrist(archive / "metadata.csv")
    folds = defaultdict(list)
    populations = defaultdict(set)
    totals = defaultdict(int)
    positive = np.zeros(len(POSES), dtype=np.int64)
    excluded = 0
    for path in files:
        _, person, source = path.stem.split("--", maxsplit=2)
        role = "test" if person in test else "validation" if person in validation else "train"
        with np.load(path, allow_pickle=False) as pack:
            y = pack["truth"]
        if not len(y):
            excluded += 1
            continue
        folds[role].append((path, source in offside))
        populations[role].add(person)
        totals[role] += len(y)
        if role == "train":
            positive += y.sum(axis=0)
    if populations["test"] != test or populations["validation"] != validation or not folds["train"]:
        raise ValueError("The full Meta cache lacks usable windows from an official held-out person")
    summary = {k: {"people": len(populations[k]), "recordings": len(folds[k]), "windows": totals[k]}
               for k in ("train", "validation", "test")}
    # Give rare positive examples more influence while keeping all negatives.
    negative = totals["train"] - positive
    weights = np.where(positive > 0, np.sqrt(negative / np.maximum(positive, 1)), 1.)
    return folds, summary, torch.from_numpy(np.clip(weights, 1, 32).astype(np.float32)), excluded


def train_block(model, optimizer, block, weights, rng):
    inputs = []
    labels = []
    for path, _ in block:
        with np.load(path, allow_pickle=False) as pack:
            inputs.append(pack["angles"])
            labels.append(pack["truth"])
    x = np.concatenate(inputs)
    y = np.concatenate(labels)
    order = rng.permutation(len(y))
    for start in range(0, len(y), 1024):
        batch = order[start:start + 1024]
        angles = torch.from_numpy(x[batch]).float()
        truth = torch.from_numpy(y[batch]).float()
        optimizer.zero_grad(set_to_none=True)
        logits = model(angles + torch.randn_like(angles) * .025)
        loss = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=weights)
        loss.backward()
        optimizer.step()


def evaluate(model, items, replay=None, *, reference=None):
    predictions = []
    preceding = []
    labels = []
    for start in range(0, len(items), FILES_PER_BLOCK):
        block = items[start:start + FILES_PER_BLOCK]
        inputs, truth, records = [], [], []
        for path, offside in block:
            with np.load(path, allow_pickle=False) as pack:
                inputs.append(pack["angles"])
                truth.append(pack["truth"])
                if replay is not None:
                    records.append((pack["frame"] // FINGER_BIN, pack["heuristic"], offside))
        joint_windows = torch.from_numpy(np.concatenate(inputs))
        scores = probabilities(model, joint_windows)
        prior = None
        if reference is not None:
            prior = probabilities(reference, joint_windows)
            preceding.append(prior)
        if replay is not None:
            offset = 0
            for expected, (frames, heuristic, offside) in zip(truth, records):
                span = slice(offset, offset + len(frames))
                previous = heuristic if prior is None else prior[span]
                replay.update(frames, expected, previous, scores[span], offside=offside)
                offset += len(frames)
        predictions.append(scores)
        labels.extend(truth)
    estimated, actual = np.concatenate(predictions), np.concatenate(labels)
    return (estimated, actual) if reference is None else (estimated, actual, np.concatenate(preceding))


def evaluation_records(items, scores, actual):
    offset = 0
    for path, offside in items:
        with np.load(path, allow_pickle=False) as pack:
            frames = pack["frame"] // FINGER_BIN
        end = offset + len(frames)
        yield frames, actual[offset:end], scores[offset:end], offside
        offset = end
    if offset != len(scores) or offset != len(actual):
        raise ValueError("Counting replay frames and predictions differ")


def counting_records(items, scores, actual):
    for frames, labels, predictions, _ in evaluation_records(items, scores, actual):
        yield frames, labels, predictions


def select_epoch_limits(items, scores, actual):
    window_limits, _ = thresholds_for(scores, actual)
    calibration = EventThresholdCalibration(window_limits, fixed_poses=COUNT_POSES)
    for frames, labels, prediction, offside in evaluation_records(items, scores, actual):
        calibration.update(frames, labels, prediction, prediction, offside=offside)
    limits, decisions = calibration.select()
    events = gesture_quality([[row["selected"][key] for key in ("hit", "false", "missed")]
                              for row in decisions.values()])
    return limits, events, decisions


def counting_test(items, scores, actual, original, calibrated):
    options = (original[THREE_COLUMN], calibrated[THREE_COLUMN])
    screenshots, poses, size = counting_replay(counting_records(items, scores, actual), original, options)
    return {"recordings": size, "before": counting_summary(options[0], screenshots[0], poses[0]),
            "after": counting_summary(options[1], screenshots[1], poses[1])}


def quality_checks(replay, prior_counting, candidate_counting):
    before, after = map(gesture_quality, replay.counts)
    previous = prior_counting["screenshots"]
    candidate = candidate_counting["screenshots"]
    checks = {
        "event_f05_preserved": after["macro_f05"] >= before["macro_f05"],
        "false_gestures_not_increased": after["false"] <= before["false"],
        "false_screenshots_not_increased": candidate["false"] <= previous["false"],
        "screenshot_hits_preserved": candidate["hit"] >= previous["hit"],
        "screenshot_sequence_detected": candidate["hit"] > 0,
    }
    return {"checks": checks, "passes": all(checks.values()), "prior_events": before,
            "candidate_events": after, "prior_counting": prior_counting, "candidate_counting": candidate_counting}


def save_state(path, state):
    temp = path.with_suffix(".part")
    torch.save(state, temp)
    temp.replace(path)


def participant_round_robin(records, rng):
    """Take one recording per participant in each round until all are used."""
    groups = defaultdict(list)
    for record in records:
        person = record[0].stem.split("--", maxsplit=2)[1]
        groups[person].append(record)
    people = list(groups)
    rng.shuffle(people)
    for participant_records in groups.values():
        rng.shuffle(participant_records)

    ordered = []
    last_person = None
    while people:
        if len(people) > 1 and people[0] == last_person:
            people = people[1:] + people[:1]
        next_round = []
        for person in people:
            ordered.append(groups[person].pop())
            if groups[person]:
                next_round.append(person)
        last_person = people[-1]
        people = next_round
    return ordered


def identity(folds, epochs, initial, *, selection=None):
    digest = hashlib.sha256(
        f"{CHECKSUM}:{epochs}:{FILES_PER_BLOCK}:{RECORDING_ORDER}:{GESTURE_BALANCE}\n".encode("ascii")
    )
    if selection is not None:
        digest.update((selection + "\n").encode("ascii"))
    if initial:
        digest.update(initial.read_bytes())
    for role, files in sorted(folds.items()):
        digest.update((role + "\n".join(path.name for path, _ in files)).encode("utf-8"))
    return digest.hexdigest()


def fit(archive, output, initial, epochs):
    folds, splits, weights, excluded = catalog(archive)
    print("Personengruppen:", splits, flush=True)
    identity_hash = identity(folds, epochs, initial, selection=EPOCH_SELECTION)
    model = GestureHead()
    incumbent = None
    incumbent_limits = None
    if initial:
        with np.load(initial, allow_pickle=False) as saved:
            model.load_state_dict({k: torch.from_numpy(saved[k].copy()) for k in model.state_dict()})
            incumbent_limits = saved["thresholds"].copy()
        incumbent = GestureHead().eval()
        incumbent.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.02)
    checkpoint = output.with_suffix(".pt")
    best = None
    history = []
    first_epoch, first_block = 1, 0
    if checkpoint.is_file():
        state = torch.load(checkpoint, weights_only=True)
        if state["identity"] != identity_hash:
            raise ValueError("Checkpoint does not match the archive or initialization")
        first_epoch, first_block = state["cursor"]
        best, history = state["best"], state["history"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.random.set_rng_state(state["torch_rng"])
        print(f"Meta-Volltraining setzt bei Epoche {first_epoch}, Block {first_block} fort.", flush=True)

    def persist(epoch, block):
        save_state(checkpoint, {"identity": identity_hash, "cursor": (epoch, block), "best": best,
                                "history": history, "model": model.state_dict(),
                                "optimizer": optimizer.state_dict(), "torch_rng": torch.random.get_rng_state()})

    train = folds["train"]
    blocks = (len(train) + FILES_PER_BLOCK - 1) // FILES_PER_BLOCK
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        ordered = participant_round_robin(train, np.random.default_rng([SEED, epoch]))
        for block in range(first_block, blocks):
            offset = block * FILES_PER_BLOCK
            selected = ordered[offset:offset + FILES_PER_BLOCK]
            train_block(model, optimizer, selected, weights, np.random.default_rng([SEED, epoch, block]))
            if (block + 1) % 8 == 0 or block + 1 == blocks:
                persist(epoch, block + 1)
            if (block + 1) % 32 == 0:
                print(f"Epoche {epoch}/{epochs}, {block + 1}/{blocks} Blöcke", flush=True)
        estimates, actual = evaluate(model, folds["validation"])
        limits, events, decisions = select_epoch_limits(folds["validation"], estimates, actual)
        average_precision = macro_ap(results(estimates, actual, limits))
        merit = (events["macro_f05"], -events["false"], average_precision)
        history.append({"epoch": epoch, "validation_macro_ap": average_precision, "validation_events": events})
        if best is None or merit > best["merit"]:
            best = {"epoch": epoch, "merit": merit, "limits": limits, "event_thresholds": decisions,
                    "model": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        persist(epoch + 1, 0)
        first_block = 0
        print(f"Epoche {epoch}/{epochs}: Validierung mAP {average_precision:.4f}, "
              f"Gesten-F0.5 {events['macro_f05']:.4f}, Fehlalarme {events['false']}", flush=True)

    model.load_state_dict(best["model"])
    original_limits = best["limits"]
    validation_scores, validation_labels = evaluate(model, folds["validation"])
    proposed_limits, counting_calibration = calibrate_three(
        counting_records(folds["validation"], validation_scores, validation_labels), original_limits)
    # A threshold selected without any correctly detected sequence is useful
    # for offline comparison, but cannot demonstrate preserved screenshots.
    apply_threshold = (proposed_limits[THREE_COLUMN] != original_limits[THREE_COLUMN]
                       and counting_calibration["after"]["screenshots"]["hit"] > 0)
    counting_calibration["applied"] = apply_threshold
    limits = proposed_limits if apply_threshold else original_limits
    replay = GestureEventMetrics(incumbent_limits if incumbent is not None else np.full(len(POSES), .5), limits)
    estimates, actual, *prior = evaluate(model, folds["test"], replay, reference=incumbent)
    by_pose = results(estimates, actual, limits)
    report = {"teacher_sha256": CHECKSUM, "archive_recordings": 25_253, "folds": splits,
              "training_recording_order": RECORDING_ORDER,
              "gesture_balance": GESTURE_BALANCE,
              "epoch_selection": EPOCH_SELECTION,
              "event_thresholds": best["event_thresholds"],
              "positive_weights_by_gesture": dict(zip(POSES, weights.tolist(), strict=True)),
              "counting_calibration": counting_calibration,
              "counting_test": counting_test(folds["test"], estimates, actual, original_limits, proposed_limits),
              "excluded_without_valid_windows": excluded, "epochs": history, "selected_epoch": best["epoch"],
              "test_macro_ap": macro_ap(by_pose), "by_pose": by_pose, "gesture_events": replay.report(),
              "notes": "Full official archive, 8 research electrodes with interpolation, causal Meta model."}
    if incumbent is not None:
        old_by_pose = results(prior[0], actual, incumbent_limits)
        report["initial_classifier"] = {"test_macro_ap": macro_ap(old_by_pose), "by_pose": old_by_pose}
        report["event_reference"] = "Initial learned classifier on the same prefix-only inputs."
        original_screens = counting_test(folds["test"], prior[0], actual, incumbent_limits, incumbent_limits)["before"]
        candidate_screens = report["counting_test"]["after" if apply_threshold else "before"]
        report["quality_review"] = quality_checks(replay, original_screens, candidate_screens)
    else:
        report["event_reference"] = "Fixed angle rules on the same prefix-only inputs."
    with output.with_suffix(".npz").open("wb") as stream:
        np.savez(stream, thresholds=np.asarray(limits, dtype=np.float32), poses=POSES,
                 **{k: v.numpy() for k, v in best["model"].items()})
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Meta-Volltraining: Blindtest-mAP {report['test_macro_ap']:.4f}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    fit(args.archive, args.output, args.initial, args.epochs)


if __name__ == "__main__":
    main()
