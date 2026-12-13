"""Fit a causal temporal EMG classifier and evaluate on unseen users and rounds."""

import argparse
from bisect import bisect_left
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fist_features import BIN_SECONDS, CONTEXT, POSES, calibration, envelopes, normalized, windows


ROOT = Path(__file__).resolve().parents[1]
RATE = 2048
CLASSES = len(POSES)


class TransferModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(18, 48), nn.LayerNorm(48), nn.GELU(),
                                     nn.Linear(48, 48), nn.GELU())
        self.temporal = nn.Sequential(nn.Linear(48 * 3, 64), nn.LayerNorm(64), nn.GELU(),
                                      nn.Dropout(.12), nn.Linear(64, 32), nn.GELU())
        self.classifier = nn.Linear(32, CLASSES)

    def forward(self, windows):
        flat = windows.flatten(2)
        energy = torch.stack((flat.mean(dim=-1), flat.amax(dim=-1)), dim=-1)
        embedded = self.encoder(torch.cat((flat, energy), dim=-1))
        contextual = torch.cat((embedded[:, -1], embedded.mean(dim=1),
                                embedded[:, -2:].mean(dim=1) - embedded[:, :2].mean(dim=1)), dim=-1)
        return self.classifier(self.temporal(contextual))


def groups(folder):
    result = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            result.append((str(data["source"]), str(data["split"]), int(data["subject"]),
                           data["x"], data["y"]))
    return result


def split_public(data):
    training = [item for item in data if (item[0] == "epn" and item[1] == "training" and item[2] % 19)
                or (item[0] == "grab" and item[2] % 5 not in (0, 1))]
    validation = [item for item in data if (item[0] == "epn" and item[1] == "training" and not item[2] % 19)
                  or (item[0] == "grab" and item[2] % 5 == 1)]
    test = [item for item in data if (item[0] == "epn" and item[1] == "testing")
            or (item[0] == "grab" and not item[2] % 5)]
    return training, validation, test


def stack(items):
    return np.concatenate([s[-2] for s in items]), np.concatenate([s[-1] for s in items])


def augment(samples, target):
    count = len(samples)
    shifts = torch.randint(-1, 2, (count, 1, 1, 1))
    if target:
        shifts *= (torch.rand((count, 1, 1, 1)) < .12)
    indices = ((torch.arange(8) + shifts) % 8).expand_as(samples)
    result = samples.gather(-1, indices)
    if not target:
        flip = torch.rand(count, 1, 1, 1) < .20
        result = torch.where(flip, result.flip(-1), result)
    shift = .075 if target else .15
    result += torch.randn(count, 1, 1, 1) * shift
    result += torch.randn(count, 1, 2, 8) * (shift * .67)
    result += torch.randn_like(result) * (shift * .33)
    result *= 1 + .10 * torch.randn(count, 1, 1, 1)
    if not target:
        result *= (torch.rand(count, 1, 1, 8) > .035)
    return result


@torch.inference_mode()
def logits(model, x):
    model.eval()
    return np.concatenate([model(torch.from_numpy(chunk.astype(np.float32))).numpy()
                           for chunk in np.array_split(x, max(1, (len(x) + 2047) // 2048))])


def public_report(model, data):
    report = {}
    for source in sorted({item[0] for item in data}):
        subset = [item for item in data if item[0] == source]
        x, y = stack(subset)
        predicted = logits(model, x).argmax(axis=1)
        hits = {label: [int(((y == i) & (predicted == i)).sum()), int((y == i).sum())]
                for i, label in enumerate(POSES)}
        report[source] = {"people": len({item[2] for item in subset}), "recording_groups": len(subset),
                          "metrics": hits}
    return report


def accuracy(report):
    rates = [good / count for dataset in report.values()
             for good, count in dataset["metrics"].values() if count]
    return sum(rates) / len(rates)


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def pretrain(args):
    data = groups(args.features)
    training, validation, testing = split_public(data)
    if not all((training, validation, testing)):
        raise ValueError("No complete public participant splits")
    # Keep the smaller wrist/forearm dataset visible in each epoch.
    by_domain = {source: stack([item for item in training if item[0] == source])
                 for source in sorted({item[0] for item in training})}
    model = TransferModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.00016)
    rng = np.random.default_rng(args.seed)
    count = sum(len(x) for x, _ in by_domain.values())
    print(f"Pretraining on {count} original windows, {len(training)} recording groups.", flush=True)
    best = -1
    for epoch in range(args.epochs):
        model.train()
        start = time.perf_counter()
        pool = {}
        for source, (x, y) in by_domain.items():
            available = [np.flatnonzero(y == label) for label in range(CLASSES)]
            pick = min(11500, len(x) // CLASSES) if source == "epn" else 3500
            pool[source] = rng.permutation(np.concatenate([rng.choice(ids, pick, replace=len(ids) < pick)
                                                           for ids in available]))
        steps = max(len(ids) for ids in pool.values()) // 640
        for step in range(steps):
            xs, ys = [], []
            for source, ids in pool.items():
                x, y = by_domain[source]
                batch = ids[step * len(ids) // steps:(step + 1) * len(ids) // steps]
                xs.append(x[batch])
                ys.append(y[batch])
            sample = torch.from_numpy(np.concatenate(xs).astype(np.float32))
            label = torch.from_numpy(np.concatenate(ys).astype(np.int64))
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(augment(sample, target=False)), label, label_smoothing=.04)
            loss.backward()
            optimizer.step()
        schedule.step()
        if (epoch + 1) % 2 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            report = public_report(model, validation)
            metric = accuracy(report)
            print(f"Epoch {epoch + 1}/{args.epochs}: validation {metric:.3f}. {time.perf_counter()-start:.1f}s", flush=True)
            if metric > best:
                best = metric
                save(args.output, {"model": model.state_dict(), "epoch": epoch + 1, "validation": report})
    checkpoint = torch.load(args.output, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    report = public_report(model, testing)
    metadata = {"train": {s: len({u for src, _, u, _, _ in training if src == s}) for s in by_domain},
                "training_windows": count, "seed": args.seed, "epoch": checkpoint["epoch"],
                "validation": checkpoint["validation"], "test": report}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


def local_rounds(folder):
    result = []
    for path in sorted(folder.glob("*.json"), key=lambda item: (item.stat().st_mtime_ns, item.name)):
        with path.open(encoding="utf-8") as file:
            doc = json.load(file)
        if doc.get("mode") in ("beat", "transition", "negative", "test"):
            result.append((path.stem, doc["mode"], doc["trials"]))
    return result


def local_signals(rounds, raw_folder, studio):
    sys.path.insert(0, str(studio))
    from studio_semg import BandCapture

    stamps = sorted(row["ms"] for _, _, trials in rounds for row in trials)
    if not stamps:
        raise ValueError("No labeled Meta Band trials")
    signals = {}
    for archive in raw_folder.glob("*.samples.jsonl"):
        if not archive.stat().st_size:
            continue
        frames = []
        with archive.open("rb") as file:
            for line in file:
                if not line.endswith(b"\n"):
                    break
                row = json.loads(line)
                stamp = row["host_received_unix_ms"]
                if stamps[0] - 2000 <= stamp <= stamps[-1] + 2400:
                    frames.append((row["sequence"], row["band_timestamp_us"], stamp, row["samples"]))
        if not frames:
            continue
        clocks = [frame[2] for frame in frames]
        for stamp in stamps:
            # The stored studio timestamp is 450 ms (beat) or 820 ms
            # (transitions) after the cue. Offsets below stay in the cue period.
            if stamp in signals or not clocks[0] <= stamp <= clocks[-1]:
                continue
            a, b = bisect_left(clocks, stamp - 1850), bisect_left(clocks, stamp + 1900)
            portion = frames[a:b]
            try:
                signals[stamp] = BandCapture.slice(portion, stamp - 225, 2336)
            except ValueError:
                pass
    return signals


def local_data(rounds, signals):
    output = {}
    for name, mode, trials in rounds:
        rows = []
        for row in trials:
            source = signals.get(row["ms"])
            label = POSES.index(row["label"]) if row["label"] in POSES else 3
            # For a transition cue the original stored end already approaches
            # the next cue. Raw expansion remains inside the requested gesture.
            if source is not None and mode == "transition":
                source = source[:1940]
            captured = np.asarray(source if source is not None else row["samples"], dtype=np.float32)
            trace = envelopes(captured, RATE)
            rows.append((label, trace, row["samples"]))
        output[name] = rows
    return output


def reference(rows):
    traces = [trace[5:] for label, trace, _ in rows if label == 0 and len(trace) > 5]
    if not traces:
        raise ValueError("Meta Band setup needs at least one usable rest recording")
    return calibration(traces)


def local_windows(rows, baseline, fitting):
    trials = []
    for label, trace, _ in rows:
        series = normalized(trace, baseline)
        if fitting:
            start = 6 if len(series) >= 12 else CONTEXT
            ends = range(start, len(series) + 1)
        else:
            ends = None
        trials.append((label, windows(series, ends)))
    return trials


def optimize_meta(model, source, baseline, epochs, rate, seed, check=()):
    torch.manual_seed(seed)
    items = local_windows(source, baseline, fitting=True)
    x = torch.from_numpy(np.concatenate([w for _, w in items]))
    y = torch.tensor([label for label, w in items for _ in w], dtype=torch.long)
    counts = torch.bincount(y, minlength=CLASSES).clamp(min=1)
    weights = (counts.max() / counts).clamp(max=3).float().sqrt()
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": rate * .35},
        {"params": model.temporal.parameters(), "lr": rate * .65},
        {"params": model.classifier.parameters(), "lr": rate}], weight_decay=.01)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for selection in torch.randperm(len(x)).split(128):
            optimizer.zero_grad(set_to_none=True)
            scores = model(augment(x[selection], target=True))
            loss = F.cross_entropy(scores, y[selection], weight=weights, label_smoothing=.04)
            loss.backward()
            optimizer.step()
        if check:
            history.append((epoch, copy.deepcopy(model.state_dict()), evaluate_inputs(model, check)))
    return history


def evaluate_inputs(model, items):
    segments = [len(window) for _, window in items]
    probabilities = logits(model, np.concatenate([window for _, window in items]))
    probabilities -= probabilities.max(axis=-1, keepdims=True)
    probabilities = np.exp(probabilities)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    cuts = np.cumsum(segments)[:-1]
    return [(label, probabilities) for (label, _), probabilities in zip(items, np.split(probabilities, cuts))]


def score_trials(trials, threshold, margin, stable=3):
    stats = {pose: [0, 0, 0] for pose in POSES}
    for label, scores in trials:
        if scores.ndim == 2:
            order = scores.argsort(axis=1)
            found = order[:, -1].copy()
            first = scores[np.arange(len(found)), found]
            second = scores[np.arange(len(found)), order[:, -2]]
            found[(found > 0) & ((first < threshold) | (first - second < margin))] = -1
        else:
            found = scores
        predictions = {int(window[0]) for i in range(len(found) - stable + 1)
                       if (window := found[i:i + stable])[0] >= 0 and (window == window[0]).all()}
        totals = stats[POSES[label]]
        totals[0] += label in predictions if label < 3 else not (predictions & {1, 2})
        totals[1] += 1
        totals[2] += bool((predictions & {1, 2}) - {label})
    return stats


def objective(stats):
    classes = [stats[p] for p in POSES[:3]]
    rates = [good / n if n else 0 for good, n, wrong in classes]
    wrong = sum(row[2] for row in stats.values()) / max(1, sum(row[1] for row in stats.values()))
    return min(rates) + .35 * sum(rates) / 3 - 1.8 * wrong


def old_score(path, rows):
    sys.path.insert(0, str(ROOT))
    from nelloz.fist import MuscleFeatures, load_fist_profile

    profile = load_fist_profile(path)
    sequence = []
    for label, _, captured in rows:
        extractor = MuscleFeatures()
        values = []
        for pos in range(0, len(captured), 16):
            feature = extractor.feed({"sequence": pos // 16, "values": sum(captured[pos:pos + 16], [])})
            if feature is not None:
                pose = profile.classify(feature)
                values.append(POSES.index(pose) if pose else -1)
        sequence.append((label, np.array(values)))
    return score_trials(sequence, 0, 0)


def save_numpy(path, model, base, threshold, margin):
    weights = {name: tensor.detach().cpu().numpy() for name, tensor in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as file:
        np.savez(file, **weights, reference=base, threshold=np.float32(threshold), margin=np.float32(margin),
                 version=np.int32(1))
    tmp.replace(path)


def adapt(args):
    meta = local_rounds(args.rounds)
    positive = [row for row in meta if row[1] in ("beat", "transition")]
    test_entries = [row for row in meta if row[1] == "test"] or positive[-2:]
    test_names = {row[0] for row in test_entries}
    train_entries = [row for row in meta if row[0] not in test_names and row[1] != "test"]
    if len([row for row in train_entries if row[1] in ("beat", "transition")]) < 3:
        raise ValueError("At least three Meta Band training rounds are needed for adaptation")
    signals = local_signals(meta, args.raw, args.studio)
    data = local_data(meta, signals)
    train_ids = [name for name, _, _ in train_entries]
    # Choose thresholds, training length and LR using whole held-out development rounds.
    validation_ids = [name for name, mode, _ in train_entries if mode in ("beat", "transition")][-2:]
    source_state = torch.load(args.pretrained, weights_only=True)["model"]
    candidates = []
    rates = (.0007, .0017, .003)
    for rate in rates:
        splits = []
        for blind in validation_ids:
            train = [row for name in train_ids if name != blind for row in data[name]]
            base = reference(train)
            model = TransferModel()
            model.load_state_dict(source_state)
            check = local_windows(data[blind], base, fitting=False)
            splits.append(optimize_meta(model, train, base, args.epochs, rate, args.seed, check))
        for i in range(1, args.epochs, 2):
            epoch = splits[0][i][0]
            raw = [trial for group in splits for trial in group[i][2]]
            for threshold in (.48, .55, .63, .72, .80, .88):
                for margin in (.12, .26):
                    metrics = score_trials(raw, threshold, margin)
                    wrong = sum(row[2] for row in metrics.values())
                    candidates.append((objective(metrics), -wrong, threshold, margin, -epoch, rate, metrics))
    _, _, threshold, margin, negative_epoch, rate, development = max(candidates)
    epoch = -negative_epoch
    train = [row for name in train_ids for row in data[name]]
    base = reference(train)
    model = TransferModel()
    model.load_state_dict(source_state)
    optimize_meta(model, train, base, epoch, rate, args.seed)
    scratch = TransferModel()
    optimize_meta(scratch, train, base, epoch, rate, args.seed)
    raw_test = [row for name, _, _ in test_entries for row in data[name]]
    scores = {}
    for name, _, _ in test_entries:
        test = local_windows(data[name], base, fitting=False)
        scores[name] = score_trials(evaluate_inputs(model, test), threshold, margin)
    joined = local_windows(raw_test, base, fitting=False)
    summary = {"training_rounds": train_ids, "calibration_rounds": validation_ids,
               "test_rounds": [name for name, _, _ in test_entries], "training_trials": len(train),
               "test_trials": len(raw_test), "extended_raw_trials": len(signals), "epochs": epoch,
               "rate": rate, "threshold": threshold, "margin": margin, "development": development,
               "held_out_by_round": scores,
               "held_out": score_trials(evaluate_inputs(model, joined), threshold, margin),
               "same_budget_no_pretraining": score_trials(evaluate_inputs(scratch, joined), threshold, margin)}
    if args.baseline:
        # Compare on the original 500 ms excerpts with identical temporal rules.
        original = [(label, envelopes(np.asarray(samples), RATE), samples) for label, _, samples in raw_test]
        summary["held_out_original_windows"] = score_trials(
            evaluate_inputs(model, local_windows(original, base, fitting=False)), threshold, margin)
        summary["previous_original_windows"] = old_score(args.baseline, raw_test)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_numpy(args.output, model, base, threshold, margin)
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    public = sub.add_parser("pretrain")
    public.add_argument("features", type=Path)
    public.add_argument("output", type=Path)
    public.add_argument("--epochs", type=int, default=30)
    personal = sub.add_parser("adapt")
    personal.add_argument("pretrained", type=Path)
    personal.add_argument("rounds", type=Path)
    personal.add_argument("raw", type=Path)
    personal.add_argument("studio", type=Path)
    personal.add_argument("output", type=Path)
    personal.add_argument("--baseline", type=Path)
    personal.add_argument("--epochs", type=int, default=30)
    for p in (public, personal):
        p.add_argument("--threads", type=int, default=3)
        p.add_argument("--seed", type=int, default=612)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    if args.epochs < 2:
        parser.error("--epochs must be at least 2")
    if args.command == "pretrain":
        args.output.parent.mkdir(exist_ok=True, parents=True)
        pretrain(args)
    else:
        adapt(args)


if __name__ == "__main__":
    main()
