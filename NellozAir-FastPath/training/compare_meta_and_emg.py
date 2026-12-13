"""Fit a direct EMG control on exactly the frozen teacher study's subjects and frames."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmark_meta_pose import CHECKSUM, FINGER_BIN, roster
from emg2pose_data import targets as finger_targets
from gesture_replay_metrics import GestureEventMetrics
from train_hand_generalized import (Network, choose_blend, macro_ap, noisy, normalize, results,
                                    thresholds_for, windows)
from train_meta_gesture_head import CONTEXT, EPOCHS, GestureHead, probabilities, validation_roster
from nelloz.hand_pose import POSES


def matched_recording(path, spectral):
    with np.load(path, allow_pickle=False) as pack:
        frame = pack["frame"] // FINGER_BIN
        labels = pack["truth"]
        teacher_angles = pack["angles"]
    if not len(frame):
        return np.empty((0, CONTEXT, 5, 8), dtype=np.float16), teacher_angles, labels, frame
    with np.load(spectral / path.name, allow_pickle=False) as pack:
        signal = pack["emg"].astype(np.float32)[..., ::2]
    # The newest usable spectrum ends at or before the matched teacher
    # output. A one-second start reference has finished before any labels.
    if frame.min() < 15 or frame.max() >= len(signal):
        raise ValueError(f"Spectral and teacher frame alignment differs for {path.name}")
    causal = normalize(signal, signal[:15])
    emg = windows(causal, CONTEXT)[frame - CONTEXT + 1].astype(np.float16)
    return emg, teacher_angles, labels, frame


def paired_data(archive, prepared, spectral):
    test = roster(archive)
    validation = validation_roster(archive)
    rows = defaultdict(list)
    notes = defaultdict(list)
    names = {path.stem for path in prepared.glob("*.npz")}
    if names != {path.stem for path in spectral.glob("*.npz")}:
        raise ValueError("The two models must cover exactly the same recordings")
    for path in sorted(prepared.glob("*.npz")):
        _, person = path.stem.split("--")
        role = "test" if person in test else "validation" if person in validation else "train"
        emg, teacher_angles, labels, frame = matched_recording(path, spectral)
        if not len(frame):
            continue
        rows[role].append((emg, teacher_angles, labels))
        notes[role].append((person, frame))
    folds = {name: tuple(torch.from_numpy(np.concatenate(group)) for group in zip(*parts))
             for name, parts in rows.items()}
    return folds, notes


@torch.inference_mode()
def direct_probabilities(model, emg):
    model.eval()
    return torch.cat([model(x.float())[0].sigmoid() for x in emg.split(4096)]).numpy()


def teacher_guidance(teacher, angles):
    estimated = probabilities(teacher, angles)
    softened = torch.from_numpy(estimated).clamp(1e-5, 1 - 1e-5).logit().div(2).sigmoid()
    pose = torch.from_numpy(finger_targets(angles[:, -1].float().numpy()))
    return softened, pose


def guidance_loss(estimate, joint, soft, angles):
    agreement = 4 * F.binary_cross_entropy_with_logits(estimate / 2, soft)
    joint_fit = F.smooth_l1_loss(joint.sigmoid(), angles, beta=.18)
    return agreement + .55 * joint_fit


def train_direct(folds, *, guidance=None, distill_weight=0.):
    x, _, y = folds["train"]
    val, _, expected = folds["validation"]
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.02)
    weights = (len(y) / y.sum(dim=0).clamp(min=1)).pow(.40).clamp(1, 18)
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad(set_to_none=True)
            estimate, joint = model(noisy(x[ids].float()))
            loss = F.binary_cross_entropy_with_logits(estimate, y[ids].float(), pos_weight=weights)
            if guidance is not None:
                soft, angles = guidance
                loss = loss + distill_weight * guidance_loss(estimate, joint, soft[ids], angles[ids])
            loss.backward()
            optimizer.step()
        prediction = direct_probabilities(model, val)
        thresholds, _ = thresholds_for(prediction, expected.numpy())
        merit = macro_ap(results(prediction, expected.numpy(), thresholds))
        if best is None or merit > best[0]:
            best = (merit, epoch, thresholds, {k: v.detach().clone() for k, v in model.state_dict().items()})
        name = "EMG mit Meta als Lehrmodell" if guidance is not None else "Direktes EMG"
        print(f"{name}, Epoche {epoch}/{EPOCHS}: mAP Validierung {merit:.4f}", flush=True)
    model.load_state_dict(best[-1])
    return model, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("spectral", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--distill-weight", type=float, default=0.)
    args = parser.parse_args()
    if not 0 <= args.distill_weight <= 1:
        parser.error("--distill-weight must be between 0 and 1")
    torch.manual_seed(28104)
    torch.set_num_threads(4)
    folds, notes = paired_data(args.archive, args.teacher / ("windows-" + CHECKSUM[:12]), args.spectral)
    teacher = GestureHead()
    with np.load(args.teacher / "gesture-head.npz", allow_pickle=False) as weights:
        teacher.load_state_dict({k: torch.from_numpy(weights[k].copy()) for k in teacher.state_dict()})
        teacher_limits = weights["thresholds"].tolist()
    guidance = None
    if args.distill_weight:
        guidance = teacher_guidance(teacher, folds["train"][1])
    direct, (_, direct_epoch, direct_limits, _) = train_direct(
        folds, guidance=guidance, distill_weight=args.distill_weight)

    val_emg, val_joints, val_labels = folds["validation"]
    val_direct = direct_probabilities(direct, val_emg)
    val_teacher = probabilities(teacher, val_joints)
    blend = choose_blend(val_direct, val_teacher, val_labels.numpy())
    val_combined = (1 - blend) * val_direct + blend * val_teacher
    combined_limits, _ = thresholds_for(val_combined, val_labels.numpy())
    test_emg, test_joints, test_labels = folds["test"]
    test_direct = direct_probabilities(direct, test_emg)
    test_teacher = probabilities(teacher, test_joints)
    test_combined = (1 - blend) * test_direct + blend * test_teacher

    heldout = test_labels.numpy()
    test_people = np.concatenate([np.repeat(person, len(frame)) for person, frame in notes["test"]])
    report = {"folds": {name: {"people": len({person for person, _ in material}),
                               "recordings": len(material), "windows": len(folds[name][0])}
                        for name, material in notes.items()},
              "direct_selected_epoch": direct_epoch, "teacher_coefficient": dict(zip(POSES, map(float, blend))),
              "distill_weight": args.distill_weight,
              "models": {}, "notes": "Offline paired research-electrode comparison; teacher uses its offline rollout."}
    direct_name = "distilled_emg" if guidance is not None else "direct_emg"
    for name, data, limits in ((direct_name, test_direct, direct_limits),
                               ("meta_joint_angles", test_teacher, teacher_limits),
                               ("combined", test_combined, combined_limits)):
        per_gesture = results(data, heldout, limits)
        replay = GestureEventMetrics(direct_limits, limits)
        start = 0
        for _, frame in notes["test"]:
            group = slice(start, start + len(frame))
            replay.update(frame, heldout[group], test_direct[group], data[group])
            start += len(frame)
        events = replay.report()["candidate"]
        by_person = {}
        for person in np.unique(test_people):
            mask = test_people == person
            labels = heldout[mask]
            if labels.any():
                by_person[str(person)] = macro_ap(results(data[mask], labels, limits))
        report["models"][name] = {"macro_ap": macro_ap(per_gesture), "by_pose": per_gesture,
                                  "events": events, "macro_ap_by_person": by_person,
                                  "totals": {metric: sum(row[metric] for row in events.values())
                                             for metric in ("hit", "false", "missed")}}
        print(name, report["models"][name]["macro_ap"], report["models"][name]["totals"], flush=True)
    report["parameter_count"] = {"direct_emg": sum(p.numel() for p in direct.parameters()),
                                 "teacher_gesture_head": sum(p.numel() for p in teacher.parameters())}
    if guidance is not None:
        with args.output.with_suffix(".npz").open("wb") as stream:
            np.savez(stream, poses=POSES, thresholds=np.asarray(direct_limits, dtype=np.float32),
                     **{k: value.detach().numpy() for k, value in direct.state_dict().items()})
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
