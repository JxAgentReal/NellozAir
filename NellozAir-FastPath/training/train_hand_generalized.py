"""Fit spectral hand detectors with continuous finger-angle supervision."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from train_hand_pose import pose_labels, subject_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.hand_features import BANDS, CONTEXT, model_input, trace
from nelloz.hand_pose import POSES


WIDTH = 2 * len(BANDS) * CONTEXT * 8
COUNT = len(POSES)


def windows(levels, n):
    return np.lib.stride_tricks.sliding_window_view(levels, n, axis=0).transpose(0, 3, 1, 2)


def normalize(levels, reference=None):
    baseline = np.quantile(levels if reference is None else reference, .20, axis=0).astype(np.float32)
    baseline = np.maximum(baseline, np.median(baseline, axis=-1, keepdims=True) - 1.25)
    return np.clip(levels - baseline, -1.5, 2.8)


def load_data(folder, original):
    original_names = {file.stem for file in original.glob("*.npz")}
    groups = {name: [] for name in ("train", "validation", "test", "original_test")}
    for path in sorted(folder.glob("*.npz")):
        stage, person = path.stem.split("--")
        subset = subject_split(person)
        with np.load(path, allow_pickle=False) as pack:
            spectra, joints, invalid = pack["emg"], pack["joints"], pack["invalid"]
        if len(spectra) < CONTEXT:
            continue
        y = pose_labels(joints, stage)[CONTEXT - 1:].astype(bool)
        q = joints[CONTEXT - 1:].astype(np.float16)
        usable = np.convolve(invalid.astype(int), np.ones(CONTEXT, dtype=int), mode="valid") == 0
        if subset == "train":
            # Keep all rare finger events. Use one window in three for the
            # slower motions and one in four in the background.
            rare = y[:, [0, 1, 4, 5, 6, 7, 8, 9]].any(axis=1)
            usable &= rare | ((np.arange(len(y)) + len(groups["train"])) % 3 == 0)
        for offset in range(2 if subset == "train" else 1):
            channels = spectra[..., offset::2]
            x = windows(normalize(channels), CONTEXT)
            baseline = None
            if subset != "train":
                old_levels = channels[:, :2]
                old_levels = np.clip(old_levels - np.quantile(old_levels, .20, axis=0).astype(np.float32), -1.5, 2.8)
                baseline = windows(old_levels, 5)[CONTEXT-5:][usable].reshape(-1, 80).astype(np.float16)
            row = (path.stem, person, x[usable].astype(np.float16), y[usable], q[usable], baseline)
            groups[subset].append(row)
            if subset == "test" and path.stem in original_names:
                groups["original_test"].append(row)
    return groups


def forward_only(groups, folder):
    """Benchmark a fixed four-second lead-in, with no later data used for normalization."""
    result = []
    warmup = round(4 / .064)
    for stem, person, *_ in groups:
        stage = stem.split("--", 1)[0]
        with np.load(folder / f"{stem}.npz", allow_pickle=False) as pack:
            spectra = pack["emg"][..., ::2]
            joints = pack["joints"]
            unusable = pack["invalid"]
        if len(spectra) <= warmup + CONTEXT:
            continue
        x = windows(normalize(spectra, spectra[:warmup]), CONTEXT)
        usable = np.convolve(unusable.astype(int), np.ones(CONTEXT, dtype=int), mode="valid") == 0
        usable[:warmup] = False
        joint = joints[CONTEXT - 1:][usable]
        y = pose_labels(joints, stage)[CONTEXT - 1:][usable]
        base = spectra[:, :2]
        base = np.clip(base - np.quantile(base[:warmup], .20, axis=0).astype(np.float32), -1.5, 2.8)
        old = windows(base, 5)[CONTEXT-5:][usable].reshape(-1, 80).astype(np.float16)
        result.append((stem, person, x[usable].astype(np.float16), y.astype(bool), joint, old))
    return result


def tensors(records):
    x, y, q = (torch.from_numpy(np.concatenate([g[i] for g in records])) for i in (2, 3, 4))
    return x, y, q


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(WIDTH, 144), nn.LayerNorm(144), nn.GELU(),
                                   nn.Linear(144, 96), nn.LayerNorm(96), nn.GELU())
        self.poses = nn.Linear(96, COUNT)
        self.angles = nn.Linear(96, 6)

    def embed(self, inputs):
        centered = inputs - inputs.mean(dim=-1, keepdim=True)
        joined = torch.cat((inputs.flatten(1), centered.flatten(1)), dim=-1)
        return self.trunk(joined)

    def forward(self, inputs):
        learned = self.embed(inputs)
        return self.poses(learned), self.angles(learned)


class TemporalNetwork(Network):
    """Share local EMG filters across time in addition to the whole-window encoder."""

    def __init__(self):
        super().__init__()
        self.temporal = nn.Conv1d(2 * len(BANDS) * 8, 48, kernel_size=3)
        self.temporal_norm = nn.LayerNorm(48)
        self.temporal_out = nn.Linear(4 * 48, self.angles.in_features)
        nn.init.zeros_(self.temporal_out.weight)
        nn.init.zeros_(self.temporal_out.bias)

    def embed(self, inputs):
        overall = super().embed(inputs)
        centered = inputs - inputs.mean(dim=-1, keepdim=True)
        local = torch.cat((inputs.flatten(2), centered.flatten(2)), dim=-1)
        local = F.gelu(self.temporal_norm(self.temporal(local.transpose(1, 2)).transpose(1, 2)))
        first, last = local[:, 0], local[:, -1]
        summary = torch.cat((last, local.mean(dim=1), last - first, local.amax(dim=1)), dim=-1)
        return overall + self.temporal_out(summary)


def noisy(data):
    n = len(data)
    shift = torch.randint(-2, 3, (n, 1, 1, 1))
    index = ((torch.arange(8) + shift) % 8).expand_as(data)
    rotated = data.gather(-1, index)
    broad = torch.randn(n, 1, 1, 1) * .17
    channel = torch.randn(n, 1, 1, 8) * .10
    band = torch.randn(n, 1, len(BANDS), 1) * .095
    sample = torch.randn_like(rotated) * .045
    mask = torch.rand(n, 1, 1, 8) > .035
    return ((rotated + broad + channel + band + sample) * mask).clamp(-1.5, 2.8)


@torch.inference_mode()
def predict(model, x):
    model.eval()
    pred = [model(part.float()) for part in x.split(4096)]
    return (torch.cat([p.sigmoid() for p, _ in pred]).numpy(),
            torch.cat([q.sigmoid() for _, q in pred]).numpy())


def curve(scores, labels):
    positive = int(labels.sum())
    total = len(labels)
    if positive == 0:
        return None, None
    order = np.argsort(-scores, kind="stable")
    ranks = labels[order].astype(np.int32)
    hits = np.cumsum(ranks)
    positions = np.arange(1, total + 1)
    precision = hits / positions
    recall = hits / positive
    ap = float(np.sum(precision * ranks) / positive)
    fpr = (positions - hits) / max(1, total - positive)
    return ap, float(np.max(recall[fpr <= .005], initial=0))


def thresholds_for(scores, labels):
    thresholds, operating_points = [], []
    for column, truth in zip(scores.T, labels.T):
        candidates = [(0., 1.01)]
        for value in np.quantile(column, np.linspace(.70, .998, 76)):
            accepted = column >= value
            hits = int((accepted & truth).sum())
            wrong = int(accepted.sum()) - hits
            if hits >= 5:
                candidates.append((1.25 * hits / max(.25 * int(truth.sum()) + hits + wrong, 1), float(value)))
        score, threshold = max(candidates)
        thresholds.append(threshold)
        operating_points.append(score)
    return thresholds, operating_points


def results(probabilities, expected, thresholds):
    output = {}
    for label, score, truth, threshold in zip(POSES, probabilities.T, expected.T, thresholds):
        ap, low_false_recall = curve(score, truth)
        accept = score >= threshold
        hits = int((accept & truth).sum())
        output[label] = {"average_precision": round(ap, 6) if ap is not None else None,
                         "recall_at_0.5_percent_false_positive_rate": (
                             round(low_false_recall, 6) if low_false_recall is not None else None),
                         "hit": hits, "positive": int(truth.sum()), "false": int(accept.sum()) - hits,
                         "threshold": float(threshold)}
    return output


def macro_ap(metrics):
    values = [row["average_precision"] for row in metrics.values() if row["average_precision"] is not None]
    return float(np.mean(values))


def old_probabilities(path, groups):
    with np.load(path, allow_pickle=False) as model:
        w = {name: model[name] for name in model.files if name != "poses"}
    x = np.concatenate([g[5] for g in groups]).astype(np.float32)
    for layer in ("0", "2"):
        x = np.maximum(0, x @ w[layer + ".weight"].T + w[layer + ".bias"])
    x = x @ w["4.weight"].T + w["4.bias"]
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def personal_reference(folder, splits):
    doc = json.loads(splits.read_text(encoding="utf-8"))
    traces = []
    for name in doc["training_rounds"]:
        with (folder / (name + ".json")).open(encoding="utf-8") as file:
            for trial in json.load(file)["trials"]:
                if trial["label"] == "rest":
                    traces.append(trace(np.asarray(trial["samples"]), 2048)[2:])
    if not traces:
        raise ValueError("Keine persönlichen Ruheaufnahmen zur Normalisierung.")
    reference = np.median(np.concatenate(traces), axis=0)
    return np.maximum(reference, np.median(reference, axis=-1, keepdims=True) - 1.25)


def choose_blend(old, new, expected):
    result = []
    for before, after, targets in zip(old.T, new.T, expected.T):
        if not targets.any():
            result.append(1.)
            continue
        # Choose on the independent validation cohort. A tie favors the
        # newer detector and avoids needlessly mixing two estimates.
        score = [(curve((1 - ratio) * before + ratio * after, targets)[0], ratio)
                 for ratio in (0., .35, .65, 1.)]
        result.append(max(score)[1])
    return np.asarray(result, dtype=np.float32)


def write_model(file, model, reference, practice, blend, old_path, *, activity_minimum=None):
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_suffix(".tmp")
    weights = {name: value.detach().numpy() for name, value in model.state_dict().items()}
    with np.load(old_path, allow_pickle=False) as archive:
        legacy = {"previous." + key: archive[key].copy() for key in archive.files
                  if key.endswith((".weight", ".bias"))}
    activity = {} if activity_minimum is None or not np.any(activity_minimum) else {
        "activity-minimum": np.asarray(activity_minimum, dtype=np.float32)}
    with temp.open("wb") as stream:
        np.savez(stream, version=np.int32(2), poses=POSES, reference=reference,
                 thresholds=np.full(COUNT, 1.01, dtype=np.float32),
                 **{"practice-thresholds": np.array(practice, dtype=np.float32)},
                 blend=blend, **weights, **legacy, **activity)
    temp.replace(file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("original_features", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("personal_rest", type=Path)
    parser.add_argument("personal_split", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    torch.manual_seed(28102)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    groups = load_data(args.features, args.original_features)
    splits = {name: {"people": len({r[1] for r in rows}), "recordings": len({r[0] for r in rows})}
              for name, rows in groups.items()}
    x, y, angles = tensors(groups.pop("train"))
    val = tensors(groups["validation"])
    test = tensors(groups["test"])
    fixed = tensors(groups["original_test"])
    print("Sitzungen:", splits, "Trainingsfenster:", len(x), flush=True)
    model = Network()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00012)
    positive = torch.nonzero(y[:, [0, 1, 4, 5, 6, 7, 8, 9]].any(dim=1)).flatten()
    weights = (len(y) / y.sum(dim=0).clamp(min=1)).pow(.40).clamp(1.0, 18)
    best = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        selection = torch.randperm(len(x))
        bonus = positive[torch.randint(len(positive), (min(len(x)//3, 40_000),))]
        ids = torch.cat((selection, bonus))
        ids = ids[torch.randperm(len(ids))]
        for batch in ids.split(1024):
            values = noisy(x[batch].float())
            target = y[batch].float()
            joints = angles[batch].float()
            optimizer.zero_grad(set_to_none=True)
            predicted, regressed = model(values)
            loss = (F.binary_cross_entropy_with_logits(predicted, target, pos_weight=weights)
                    + .65 * F.smooth_l1_loss(regressed.sigmoid(), joints, beta=.18))
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch % 2 == 0 or epoch == args.epochs:
            guess, ar = predict(model, val[0])
            expected = val[1].numpy()
            practice, _ = thresholds_for(guess, expected)
            result = results(guess, expected, practice)
            metric = macro_ap(result)
            err = float(np.mean(abs(ar - val[2].numpy())))
            print(f"Epoche {epoch}/{args.epochs}: mAP Validierung {metric:.3f}, Winkelziel-MAE {err:.3f}", flush=True)
            if best is None or metric > best[0]:
                best = (metric, epoch, practice, {k: v.detach().clone() for k, v in model.state_dict().items()})
    _, epoch, _, winning = best
    model.load_state_dict(winning)
    val_old = old_probabilities(args.baseline, groups["validation"])
    val_new, _ = predict(model, val[0])
    val_labels = val[1].numpy()
    old_thresholds, _ = thresholds_for(val_old, val_labels)
    blend = choose_blend(val_old, val_new, val_labels)
    practice, _ = thresholds_for((1 - blend) * val_old + blend * val_new, val_labels)
    fixed_probs, _ = predict(model, fixed[0])
    test_probs, angle_pred = predict(model, test[0])
    fixed_old = old_probabilities(args.baseline, groups["original_test"])
    test_old = old_probabilities(args.baseline, groups["test"])
    baseline = results(fixed_old, fixed[1].numpy(), old_thresholds)
    same = results((1 - blend) * fixed_old + blend * fixed_probs, fixed[1].numpy(), practice)
    out = results((1 - blend) * test_old + blend * test_probs, test[1].numpy(), practice)
    all_baseline = results(test_old, test[1].numpy(), old_thresholds)
    baseline_ap, upgraded_ap = macro_ap(baseline), macro_ap(same)
    summary = {"splits": splits, "training_windows": len(x), "epoch": epoch,
               "same_test_previous_macro_ap": baseline_ap, "same_test_new_macro_ap": upgraded_ap,
               "all_test_new_macro_ap": macro_ap(out),
               "all_test_previous_macro_ap": macro_ap(all_baseline),
               "all_test_angle_mae_0_to_1": float(np.mean(abs(angle_pred - test[2].numpy()))),
               "validation_blend": dict(zip(POSES, map(float, blend))),
               "same_test_previous": baseline, "same_test_new": same, "all_test_new": out,
               "all_test_previous": all_baseline}
    causal = forward_only(groups["test"], args.features)
    causal_x, causal_y, _ = tensors(causal)
    causal_old = old_probabilities(args.baseline, causal)
    causal_new, _ = predict(model, causal_x)
    causal_labels = causal_y.numpy()
    before = results(causal_old, causal_labels, old_thresholds)
    after = results((1 - blend) * causal_old + blend * causal_new, causal_labels, practice)
    summary["forward_only"] = {"lead_in_seconds": 4, "windows": len(causal_x),
                                "previous_macro_ap": macro_ap(before), "new_macro_ap": macro_ap(after),
                                "previous": before, "new": after}
    reference = personal_reference(args.personal_rest, args.personal_split)
    write_model(args.output, model, reference, practice, blend, args.baseline)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"mAP matched test: {baseline_ap:.3f} → {upgraded_ap:.3f}. Full test {macro_ap(out):.3f}.", flush=True)


if __name__ == "__main__":
    main()
