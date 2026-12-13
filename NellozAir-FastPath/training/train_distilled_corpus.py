"""Compare direct and teacher-supervised EMG heads on the complete causal archive."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from compare_meta_and_emg import (direct_probabilities, guidance_loss, matched_recording,
                                  teacher_guidance)
from gesture_replay_metrics import GestureEventMetrics
from train_hand_generalized import Network, macro_ap, noisy, results, thresholds_for
from train_meta_corpus import (FILES_PER_BLOCK, GESTURE_BALANCE, RECORDING_ORDER, SEED, catalog, identity,
                               participant_round_robin, save_state)
from train_meta_gesture_head import EPOCHS, GestureHead
from nelloz.hand_pose import POSES


MODEL_NAMES = ("direct_emg", "distilled_emg")
DISTILL_WEIGHT = .55


def guidance_cache(teacher, angles, destination):
    if not destination.is_file():
        soft, joints = teacher_guidance(teacher, torch.from_numpy(angles))
        stage = destination.with_suffix(".part")
        with stage.open("wb") as stream:
            np.savez(stream, soft=soft.numpy().astype(np.float16), joints=joints.numpy().astype(np.float16))
        stage.replace(destination)
    with np.load(destination, allow_pickle=False) as pack:
        return pack["soft"], pack["joints"]


def train_block(models, optimizers, teacher, records, spectral, cached, weights, rng):
    aligned = []
    for path, _ in records:
        emg, angles, y, _ = matched_recording(path, spectral)
        soft, joints = guidance_cache(teacher, angles, cached / path.name)
        aligned.append((emg, y, soft, joints))
    x, y, soft, joints = (np.concatenate(part) for part in zip(*aligned))
    perm = rng.permutation(len(y))
    for start in range(0, len(y), 1024):
        indexes = perm[start:start + 1024]
        emg = noisy(torch.from_numpy(x[indexes]).float())
        actual = torch.from_numpy(y[indexes]).float()
        softened = torch.from_numpy(soft[indexes]).float()
        poses = torch.from_numpy(joints[indexes]).float()
        for i, (model, optimizer) in enumerate(zip(models, optimizers)):
            optimizer.zero_grad(set_to_none=True)
            scores, estimated = model(emg)
            loss = F.binary_cross_entropy_with_logits(scores, actual, pos_weight=weights)
            if i:
                loss = loss + DISTILL_WEIGHT * guidance_loss(scores, estimated, softened, poses)
            loss.backward()
            optimizer.step()


def evaluate(models, records, spectral, replay=None):
    estimates = ([], [])
    expected = []
    for start in range(0, len(records), FILES_PER_BLOCK):
        block = records[start:start + FILES_PER_BLOCK]
        aligned = [matched_recording(path, spectral) for path, _ in block]
        x = torch.from_numpy(np.concatenate([row[0] for row in aligned]))
        scores = [direct_probabilities(model, x) for model in models]
        expected.extend(row[2] for row in aligned)
        for group, values in zip(estimates, scores):
            group.append(values)
        if replay is not None:
            offset = 0
            for (_, _, labels, frames), (_, offside) in zip(aligned, block):
                group = slice(offset, offset + len(labels))
                replay.update(frames, labels, scores[0][group], scores[1][group], offside=offside)
                offset += len(labels)
    return [np.concatenate(part) for part in estimates], np.concatenate(expected)


def fit(archive, teacher_path, output, epochs):
    folds, splits, weights, excluded = catalog(archive)
    spectral = archive / "features"
    print("Gepaarte Personengruppen:", splits, flush=True)
    teacher = GestureHead().eval()
    with np.load(teacher_path, allow_pickle=False) as pack:
        teacher.load_state_dict({k: torch.from_numpy(pack[k].copy()) for k in teacher.state_dict()})
    digest = hashlib.sha256(teacher_path.read_bytes()).hexdigest()
    cached = archive / ("distillation-" + digest[:12])
    cached.mkdir(exist_ok=True)
    models = (Network(), Network())
    models[1].load_state_dict(models[0].state_dict())
    optimizers = [torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02) for model in models]
    key = identity(folds, epochs, teacher_path)
    marker = output.with_suffix(".pt")
    first_epoch, first_block = 1, 0
    best = [None, None]
    history = []
    if marker.is_file():
        state = torch.load(marker, weights_only=True)
        if state["identity"] != key:
            raise ValueError("Distillation checkpoint does not match the paired archive and Meta model")
        first_epoch, first_block = state["cursor"]
        best, history = state["best"], state["history"]
        for model, model_weights in zip(models, state["models"]):
            model.load_state_dict(model_weights)
        for optimizer, saved in zip(optimizers, state["optimizers"]):
            optimizer.load_state_dict(saved)
        torch.random.set_rng_state(state["torch_rng"])

    def persist(epoch, block):
        save_state(marker, {"identity": key, "cursor": (epoch, block), "best": best, "history": history,
                            "models": [m.state_dict() for m in models],
                            "optimizers": [o.state_dict() for o in optimizers],
                            "torch_rng": torch.random.get_rng_state()})

    training = folds["train"]
    block_count = (len(training) + FILES_PER_BLOCK - 1) // FILES_PER_BLOCK
    for epoch in range(first_epoch, epochs + 1):
        for model in models:
            model.train()
        ordered = participant_round_robin(training, np.random.default_rng([SEED, epoch]))
        for block in range(first_block, block_count):
            start = block * FILES_PER_BLOCK
            selected = ordered[start:start + FILES_PER_BLOCK]
            train_block(models, optimizers, teacher, selected, spectral, cached, weights,
                        np.random.default_rng([SEED, epoch, block]))
            if (block + 1) % 8 == 0 or block + 1 == block_count:
                persist(epoch, block + 1)
            if (block + 1) % 32 == 0:
                print(f"Epoche {epoch}/{epochs}, {block + 1}/{block_count} Blöcke", flush=True)
        estimates, actual = evaluate(models, folds["validation"], spectral)
        epoch_metrics = {}
        for i, (name, prediction) in enumerate(zip(MODEL_NAMES, estimates)):
            limits, _ = thresholds_for(prediction, actual)
            metric = macro_ap(results(prediction, actual, limits))
            epoch_metrics[name] = metric
            if best[i] is None or metric > best[i]["merit"]:
                best[i] = {"epoch": epoch, "merit": metric, "limits": limits,
                           "model": {k: v.detach().clone() for k, v in models[i].state_dict().items()}}
        history.append({"epoch": epoch, **epoch_metrics})
        persist(epoch + 1, 0)
        first_block = 0
        print(f"Epoche {epoch}/{epochs}: {epoch_metrics}", flush=True)

    for model, fitted in zip(models, best):
        model.load_state_dict(fitted["model"])
    replay = GestureEventMetrics(best[0]["limits"], best[1]["limits"])
    estimates, actual = evaluate(models, folds["test"], spectral, replay)
    report = {"teacher_sha256": digest, "distill_weight": DISTILL_WEIGHT, "archive_recordings": 25_253,
              "training_recording_order": RECORDING_ORDER,
              "gesture_balance": GESTURE_BALANCE,
              "positive_weights_by_gesture": dict(zip(POSES, weights.tolist(), strict=True)),
              "folds": splits, "recordings_without_valid_windows": excluded, "epochs": history,
              "gesture_events": replay.report(), "models": {}}
    for name, scores, fitted in zip(MODEL_NAMES, estimates, best):
        by_pose = results(scores, actual, fitted["limits"])
        report["models"][name] = {"macro_ap": macro_ap(by_pose), "by_pose": by_pose,
                                  "selected_epoch": fitted["epoch"]}
    with output.with_suffix(".npz").open("wb") as stream:
        fitted = best[1]
        np.savez(stream, thresholds=np.asarray(fitted["limits"], dtype=np.float32), poses=POSES,
                 **{k: v.numpy() for k, v in fitted["model"].items()})
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: row["macro_ap"] for name, row in report["models"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    fit(args.archive, args.teacher, args.output, args.epochs)


if __name__ == "__main__":
    main()
