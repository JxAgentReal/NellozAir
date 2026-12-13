"""Adapt public hand-pose detectors using separate right-hand Studio recordings."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fist_features import envelopes, normalized, windows

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.hand_pose import HOLD, POSES
from nelloz.hand_features import CONTEXT, model_input, trace as spectral_trace
from train_hand_generalized import Network


LABELS = {
    "point": "point", "peace": "peace", "fist": "grip", "open": "spread",
    "knob-left": "grip", "knob-right": "grip", "snap": "middle-snap",
    "wiggle": "wiggle", "zoom-in": "curl-flow", "zoom-out": "extend-flow",
    "little": "little-tap", "ring": "ring-tap", "count-one": "one",
    "count-two": "two", "count-three": "three",
}
# Other confirmed gestures can be command negatives while still containing a
# genuine pose. Keep their command labels for sequence replay, not pose loss.
BACKGROUND = {"rest"}


def recordings(folder, reference, version, *, include_unconfirmed=False):
    examples = []
    for path in sorted(folder.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("gesture") not in LABELS.keys() | BACKGROUND:
            continue
        if row.get("role") not in ("train", "check") or row.get("hand") != "right":
            continue
        confirmed = row.get("version") == 2 and row.get("label_source") == "studio_prompt_user_confirmed"
        if not confirmed and not include_unconfirmed:
            continue
        samples = np.asarray(row["samples"])
        if samples.ndim != 2 or samples.shape[1] != 8 or not np.isfinite(samples).all():
            continue
        # A window may use pre-cue context, but its final sample must follow the cue.
        cue_bins = max(0, round((row["cue_ms"] - row["start_ms"]) / 64)) if confirmed else 0
        if version == 2:
            signal = normalized(spectral_trace(samples, row["sample_rate"]), reference)
            if len(signal) < CONTEXT:
                continue
            spectral = np.lib.stride_tricks.sliding_window_view(signal, CONTEXT, axis=0).transpose(0, 3, 1, 2)
            start = max(2, cue_bins + 1 - CONTEXT)
            clips = model_input(spectral[start:start + 24])
        else:
            signal = normalized(envelopes(samples, row["sample_rate"]), reference)
            start = max(2, cue_bins - 4)
            clips = windows(signal)[start:start + 24].reshape(-1, 80)
        if len(clips) != 24:
            continue
        examples.append((row["round"], row["role"], LABELS.get(row["gesture"]), clips))
    return examples


def pooled(scores, length):
    if length <= 1:
        return torch.amax(scores, dim=1)
    return scores.unfold(1, length, 1).amin(dim=-1).amax(dim=1)


def classify_threshold(values, labels):
    positives = int(labels.sum())
    if positives < 5 or len(labels) - positives < 18:
        return None
    for threshold in (.50, .58, .66, .72, .79, .85, .91, .95, .98):
        hits = values >= threshold
        good = int((hits & labels).sum())
        wrong = int((hits & ~labels).sum())
        if good / positives >= .70 and wrong == 0:
            return threshold
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("fist", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-unconfirmed", action="store_true", help="Allow old, prompt-only Studio recordings")
    args = parser.parse_args()
    torch.manual_seed(281)
    torch.set_num_threads(2)
    with np.load(args.fist, allow_pickle=False) as profile:
        reference = profile["reference"]
    with np.load(args.pretrained, allow_pickle=False) as src:
        if tuple(src["poses"]) != POSES:
            raise ValueError("Unexpected public hand model format")
        version = int(src["version"]) if "version" in src else 1
        if version == 2:
            reference = src["reference"].copy()
        previous = {k: torch.from_numpy(src[k].copy()) for k in src.files
                    if k.endswith((".weight", ".bias")) and not k.startswith("previous.")}
        ensemble = {k: src[k].copy() for k in src.files if k == "blend" or k.startswith("previous.")}
        practice = src["practice-thresholds"].copy()
    if version == 2:
        model = Network()
        encoder, head_layer = model.trunk, model.poses
        weight_key, bias_key = "poses.weight", "poses.bias"
    elif version == 1:
        model = nn.Sequential(nn.Linear(80, 96), nn.ReLU(), nn.Linear(96, 64),
                              nn.ReLU(), nn.Linear(64, len(POSES)))
        encoder, head_layer = model[:4], model[4]
        weight_key, bias_key = "4.weight", "4.bias"
    else:
        raise ValueError("Unsupported hand model version")
    model.load_state_dict(previous)
    material = recordings(args.recordings, reference, version, include_unconfirmed=args.include_unconfirmed)
    train = [row for row in material if row[1] == "train"]
    tune = [row for row in material if row[1] == "check"]
    round_ids = sorted({row[0] for row in tune})
    if len(round_ids) < 2 or not train:
        raise ValueError("Mindestens eine Trainingsaufnahme und zwei getrennte Prüfrunden benötigt.")
    if ({row[0] for row in train} & set(round_ids)):
        raise ValueError("Eine Runde kann nur zum Training oder zur Prüfung gehören.")
    # Reserve one whole check round per gesture for final evaluation. The
    # first check round determines each detector's threshold.
    by_label = {label: sorted({row[0] for row in tune if row[2] == label}) for label in (*POSES, None)}
    split = {r for ids in by_label.values() if len(ids) >= 2 for r in ids[::2]}
    calibration_set = [row for row in tune if row[0] in split]
    blind_set = [row for row in tune if row[0] not in split]
    eligible = {pose for pose in POSES if len(by_label[pose]) >= 2}
    if not eligible or not calibration_set or not blind_set:
        raise ValueError("Für jede neue Geste zwei getrennte Prüfrunden aufnehmen.")

    def tensors(rows, pose):
        x = torch.from_numpy(np.stack([row[-1] for row in rows]))
        return x, torch.tensor([row[2] == pose for row in rows], dtype=torch.bool)

    # Freeze the public encoder and adapt each observed decision boundary.
    # A model action is enabled only with real examples and independent checks.
    encoder.requires_grad_(False)
    count = Counter(row[2] for row in train)
    thresholds = np.full(len(POSES), 1.01, dtype=np.float32)
    result = {}
    for i, pose in enumerate(POSES):
        if pose not in eligible or count[pose] < 8 or len(train) - count[pose] < 8:
            continue
        x, y = tensors(train, pose)
        stable = min(9, max(1, round(HOLD[pose] / .064) + 1))
        with torch.no_grad():
            embed = encoder(x)
        head = nn.Linear(head_layer.in_features, 1)
        with torch.no_grad():
            head.weight.copy_(previous[weight_key][i:i + 1])
            head.bias.copy_(previous[bias_key][i:i + 1])
        optimizer = torch.optim.AdamW(head.parameters(), lr=.008, weight_decay=.02)
        for _ in range(90):
            optimizer.zero_grad(set_to_none=True)
            detection = pooled(head(embed).squeeze(-1), stable)
            loss = .65 * F.softplus(-detection[y]).mean() + .35 * F.softplus(detection[~y]).mean()
            loss.backward()
            optimizer.step()

        def probabilities(rows):
            values, truth = tensors(rows, pose)
            with torch.no_grad():
                score = pooled(head(encoder(values)).squeeze(-1), stable).sigmoid()
            return score, truth

        val, truth = probabilities(calibration_set)
        limit = classify_threshold(val, truth)
        estimates, truth = probabilities(blind_set)
        if limit is None:
            continue
        accepted = estimates >= limit
        right, wrong = int((accepted & truth).sum()), int((accepted & ~truth).sum())
        total, negatives = int(truth.sum()), int((~truth).sum())
        result[pose] = {"hit": right, "positives": total, "false": wrong, "negatives": negatives}
        if total >= 5 and negatives >= 18 and right / total >= .70 and not wrong:
            thresholds[i] = limit
            practice[i] = limit
            if "blend" in ensemble:
                ensemble["blend"][i] = 1
            with torch.no_grad():
                head_layer.weight[i].copy_(head.weight[0])
                head_layer.bias[i].copy_(head.bias[0])
    if not (thresholds <= 1).any():
        raise ValueError(f"Kein persönlicher Detektor hat die unabhängige Prüfung bestanden. {result}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.output.with_suffix(".tmp")
    spectral = {"version": np.int32(2), "reference": reference} if version == 2 else {}
    with tmp.open("wb") as stream:
        np.savez(stream, poses=POSES, thresholds=thresholds, **{"practice-thresholds": practice},
                 **spectral, **ensemble, **{k: v.detach().numpy() for k, v in model.state_dict().items()})
    tmp.replace(args.output)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
