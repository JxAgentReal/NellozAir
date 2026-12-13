"""Learn contact events directly from time-aligned retail sEMG recordings."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from studio_semg import FRAME_SAMPLES, PERIOD_US
from . import signal
from .pocket_bench import SEED, local_trials, predict_tcn, public_trials, train_tcn
from .pocket_continuous import dossiers, scan
from .pocket_event_signal import (CausalEnvelope, CONTEXT, DELAY, DILATIONS, DIRECT_MARGIN, DIRECT_THRESHOLD,
                                  EventFilter, EventWeights, TARGET_WIDTH, THREE, rotate_channels)
from .pocket_clocked import TRACE_RADIUS, contact_evidence, smooth_contact
from .pocket_signal import LOCAL, MIN_SAMPLES, temporal_features
from .pocket_peak import CONSERVATIVE_THRESHOLD, PeakGate
from .transfer_meta_data import meta_train_names


SAMPLE_MS = 1000 / signal.BAND_HZ
OTHER = "other"
FOREIGN = ("other_first", "other_second")


@dataclass(frozen=True)
class Cue:
    label: str
    onset: int
    cut: int
    stop: int


@dataclass(frozen=True)
class Sequence:
    signals: np.ndarray
    cues: tuple[Cue, ...]
    raw: np.ndarray
    quiet: np.ndarray


@dataclass(frozen=True)
class Session:
    capture: str
    ident: str
    sequences: tuple[Sequence, ...]
    unmatched: int


def encode_pairs(session, pair, *, split_foreign=False):
    """Keep neighbouring cues as boundaries, even when they are outside the pair."""
    symbols = dict(zip(("rest", *pair), THREE, strict=True))
    if split_foreign:
        remaining = (finger for finger in LOCAL[1:] if finger not in pair)
        symbols.update(zip(remaining, FOREIGN, strict=True))
    sequences = tuple(replace(sequence, cues=tuple(
        replace(cue, label=symbols.get(cue.label, OTHER)) for cue in sequence.cues))
        for sequence in session.sequences)
    return replace(session, sequences=sequences)


def match_window(raw, target, center, tolerance):
    """Align a stored measurement by exact multi-channel sample equality."""
    low, high = max(0, center - tolerance), min(len(raw) - len(target) + 1, center + tolerance + 1)
    if high <= low:
        return None
    starts = np.flatnonzero(np.all(raw[low:high, :3] == target[0, :3], axis=1))
    for relative in starts[np.argsort(np.abs(starts + low - center))]:
        begin = low + int(relative)
        if np.array_equal(raw[begin:begin + len(target)], target):
            return begin
    return None


def recorded_onset(raw, begin, length):
    """Locate activation inside the exact historical cut, using surrounding rest."""
    left = max(0, begin - 256)
    preceding = raw[left:begin]
    cropped = raw[begin:begin + length]
    if len(preceding) < 160:
        return begin + 128
    whole_blocks = len(cropped) // signal.HOP
    base = temporal_features(preceding[:len(preceding) // signal.HOP * signal.HOP])[:, 8:]
    shift = temporal_features(cropped[:whole_blocks * signal.HOP])[:, 8:]
    baseline = np.quantile(base, .40, axis=0)
    rate = np.sort(shift - baseline, axis=1)[:, -3:].mean(axis=1)
    # Stay near the original Beat cut convention if the waveform rises twice.
    peak = int(np.argmax(rate[:12]))
    threshold = max(.13, float(rate[peak]) * .22)
    if rate[peak] < .20:
        return begin + 128
    onset = peak
    while onset > max(0, peak - 7) and rate[onset - 1] > threshold:
        onset -= 1
    return begin + onset * signal.HOP


def prepare(path, doc, start, end):
    frames = list(scan(path, start - 1550, end + 950))
    cues = sorted(doc["trials"], key=lambda cue: cue["start_ms"])
    quiet = signal.select_span(frames, start - 1300, start - 250).samples
    identifiers = np.asarray([f[0] for f in frames])
    clocks = np.asarray([f[1] for f in frames])
    received = np.asarray([f[2] for f in frames])
    gap = (np.diff(identifiers) != 1) | (np.abs(np.diff(clocks) - FRAME_SAMPLES * PERIOD_US) > 2500)
    bounds = [0, *(np.flatnonzero(gap) + 1), len(frames)]
    seen = set()
    sequences = []
    for left, right in zip(bounds, bounds[1:]):
        if right - left < 40:
            continue
        zone = received[left:right] * 1000 - clocks[left:right]
        offset = float(np.quantile(zone, .15))
        origin = (clocks[left] + offset) / 1000
        raw = np.asarray([frame[3] for frame in frames[left:right]], dtype=np.uint16).reshape(-1, 8)
        end_ms = origin + len(raw) * SAMPLE_MS
        points = []
        for i, cue in enumerate(cues):
            if i in seen or not origin - 225 <= cue["start_ms"] <= end_ms + 225:
                continue
            target = np.asarray(cue["samples"], dtype=np.uint16)
            center = round((cue["start_ms"] - origin) / SAMPLE_MS)
            begin = match_window(raw, target, center, round(230 / SAMPLE_MS))
            if begin is None:
                continue
            label = cue["label"]
            onset = recorded_onset(raw, begin, len(target)) if label != "rest" else begin + len(target) // 2
            points.append(Cue(label, round(onset / signal.HOP), begin // signal.HOP,
                              (begin + len(target)) // signal.HOP))
            seen.add(i)
        if points:
            aligned = raw[:len(raw) // signal.HOP * signal.HOP]
            sequence = CausalEnvelope(quiet).batch(aligned)
            sequences.append(Sequence(sequence, tuple(sorted(points, key=lambda cue: cue.onset)), aligned, quiet))
    return Session(path.name, doc["session_id"], tuple(sequences), len(cues) - len(seen))


def captured_cue(label, cue_time, active, cropped, quiet_start, quiet, span_start, span):
    available = round((span_start - quiet_start) / SAMPLE_MS)
    if available < round(700 / SAMPLE_MS) or available > len(quiet):
        return None
    raw = np.concatenate((quiet[:available], span))
    origin = quiet_start
    match = match_window(raw, cropped, available + len(span) // 3, len(span))
    if match is None:
        return None
    if label == "rest":
        activation = match + len(cropped) // 2
    elif active:
        activation = recorded_onset(raw, match, len(cropped))
    else:
        activation = round((cue_time + 100 - origin) / SAMPLE_MS)
    cue = Cue(label, round(activation / signal.HOP), match // signal.HOP, (match + len(cropped)) // signal.HOP)
    clean = raw[:len(raw) // signal.HOP * signal.HOP]
    return Sequence(CausalEnvelope(quiet).batch(clean), (cue,), clean, quiet)


def supervision(sequence, labels=THREE):
    examples = []
    target_width = 56
    known = sequence.cues
    for i, cue in enumerate(known):
        if cue.label not in labels:
            continue
        start = cue.onset - CONTEXT - 10
        stop = start + target_width
        if start < 0 or stop > len(sequence.signals):
            continue
        features = sequence.signals[start:stop]
        target = np.full(target_width, -100, dtype=np.int64)
        previous = known[i - 1].onset if i else -100
        following = known[i + 1].onset if i + 1 < len(known) else len(sequence.signals) + 100
        if cue.label == "rest":
            begin, end = max(cue.cut + 1, previous + 11), min(cue.stop - 1, following - 5)
        else:
            begin, end = max(cue.onset - 7, previous + 12), min(cue.onset + 15, following - 5)
        if end <= begin:
            continue
        target[max(0, begin - start):min(target_width, end - start)] = 0
        if cue.label != "rest":
            first = cue.onset + DELAY - start
            last = min(first + TARGET_WIDTH, end - start)
            if first >= last:
                continue
            target[first:last] = labels.index(cue.label)
        examples.append((features, target))
    return examples


class EventNetwork(nn.Module):
    def __init__(self, outputs=len(THREE)):
        super().__init__()
        self.stem = nn.Conv1d(32, 32, 1)
        self.layers = nn.ModuleList(nn.Conv1d(32, 32, 3, dilation=dilation) for dilation in DILATIONS)
        self.head = nn.Conv1d(32, outputs, 1)

    def forward(self, sequence):
        values = self.stem(sequence.transpose(1, 2)).relu()
        for layer in self.layers:
            values = values + layer(nn.functional.pad(values, (layer.dilation[0] * 2, 0))).relu()
        return self.head(values)


def fit(sessions, seed, initial=None, rotate=False, labels=THREE):
    examples = [example for session in sessions for seq in session.sequences for example in supervision(seq, labels)]
    if not examples:
        raise ValueError("Keine ausgerichteten Trainingskontakte gefunden.")
    x = np.stack([example[0] for example in examples])
    target = np.stack([example[1] for example in examples])
    counts = np.bincount(target[target >= 0], minlength=len(labels))
    if not np.all(counts):
        raise ValueError("Mindestens eine Ereignisklasse fehlt.")
    mean = np.mean(x, axis=(0, 1))
    scale = np.maximum(.25, np.std(x, axis=(0, 1)))
    xx, yy = torch.from_numpy((x - mean) / scale), torch.from_numpy(target)
    torch.manual_seed(seed)
    net = EventNetwork(len(labels))
    if initial is not None:
        net.load_state_dict(initial)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.025)
    weights = torch.tensor((counts.max() / counts) ** .42, dtype=torch.float32)
    for _ in range(52):
        for batch in torch.randperm(len(xx)).split(24):
            inputs = xx[batch] + .10 * torch.randn(len(batch), 1, xx.shape[-1])
            inputs += .09 * torch.randn_like(inputs)
            if rotate:
                turn = int(torch.randint(-2, 3, ()).item())
                inputs = inputs.reshape(*inputs.shape[:2], 4, 8).roll(turn, dims=-1).flatten(start_dim=2)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(inputs), yy[batch], weight=weights, label_smoothing=.018)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optimizer.step()
    return net.eval(), mean, scale


@torch.no_grad()
def logits(fitted, sequence):
    net, mean, scale = fitted
    values = torch.from_numpy((sequence - mean) / scale)
    results = []
    for start in range(0, len(values), 2048):
        left = max(0, start - CONTEXT)
        inputs = values[left:start + 2048]
        results.append(net(inputs[None])[0].transpose(0, 1)[start - left:].softmax(dim=1).numpy())
    return np.concatenate(results)


def events(probabilities, threshold=.52, margin=.14, *, minimum_gap=8, same_finger_gap=None):
    gate = EventFilter(threshold, margin, minimum_gap, same_finger_gap)
    for probabilities_at_time in probabilities:
        candidate = gate.push(probabilities_at_time)
        if candidate is not None:
            yield candidate["position"], candidate["label"], candidate["score"]


def peak_events(sequence, fitted):
    gate = PeakGate(sequence.quiet, CONSERVATIVE_THRESHOLD)
    if not sequence.cues:
        return []
    start = max(0, sequence.cues[0].cut - 21)
    detected = []
    for i in range(start, len(sequence.signals)):
        block = sequence.raw[i * signal.HOP:(i + 1) * signal.HOP]
        result = gate.push(block)
        if result is None:
            continue
        position, windows = result
        probs = predict_tcn(fitted, np.asarray([temporal_features(raw) for raw in windows])).mean(axis=0)
        second, best = np.argsort(probs)[-2:]
        if best and probs[best] >= .62 and probs[best] - probs[second] >= .20:
            detected.append((start + position, THREE[best], float(probs[best])))
    return detected


def confirm_events(sequence, direct_probabilities, isolated):
    results = {"rescored": [], "confirmed": []}
    for position, event_label, _ in events(direct_probabilities, DIRECT_THRESHOLD, DIRECT_MARGIN):
        windows = []
        for before in (2, 4, 6):
            begin = max(0, (position - before) * signal.HOP)
            raw = sequence.raw[begin:begin + MIN_SAMPLES]
            if len(raw) == MIN_SAMPLES:
                windows.append(temporal_features(raw))
        if not windows:
            continue
        secondary = predict_tcn(isolated, np.asarray(windows)).mean(axis=0)
        fused = .40 * direct_probabilities[position + DELAY] + .60 * secondary
        second, best = np.argsort(fused)[-2:]
        if best and fused[best] >= .65 and fused[best] - fused[second] >= .22:
            results["rescored"].append((position, THREE[best], float(fused[best])))
        chosen = int(np.argmax(secondary))
        if chosen and THREE[chosen] == event_label and secondary[chosen] >= .70:
            results["confirmed"].append((position, event_label, float(fused[chosen])))
    # One physical contact can start more than one short activation.
    for name in results:
        pruned = []
        for candidate in results[name]:
            if pruned and candidate[0] - pruned[-1][0] < 12:
                if candidate[2] > pruned[-1][2]:
                    pruned[-1] = candidate
            else:
                pruned.append(candidate)
        results[name] = pruned
    return results


def assigned_contacts(sequence, detected):
    valid = [cue for cue in sequence.cues if cue.label != "rest"]
    stations = np.asarray([cue.onset for cue in valid])
    assignments = [[] for _ in valid]
    for position, label, _ in detected:
        if not valid:
            break
        closest = int(np.argmin(np.abs(stations - position)))
        if abs(valid[closest].onset - position) <= 11:
            assignments[closest].append((position, label))
    return zip(valid, assignments, strict=True)


def score(sequence, detected):
    counts = Counter()
    for cue in [cue for cue in sequence.cues if cue.label == "rest"]:
        counts["rest_windows"] += 1
        rest_events = sum(cue.cut <= position <= cue.stop for position, *_ in detected)
        counts["rest_false"] += int(rest_events > 0)
        counts["rest_events"] += rest_events
    for cue, matches in assigned_contacts(sequence, detected):
        if cue.label not in THREE[1:]:
            continue
        counts["contacts"] += 1
        if not matches:
            counts["missed"] += 1
            continue
        _, closest = min(matches, key=lambda match: abs(match[0] - cue.onset))
        counts["correct" if closest == cue.label else "wrong"] += 1
        counts["extras"] += len(matches) - 1
    return counts


def measured_slots(sequence, detected):
    confidence = {(position, label): float(probability) for position, label, probability in detected}
    return [{"expected": cue.label, "events": [{"label": label,
                "delta_ms": round((position - cue.onset) * signal.HOP * SAMPLE_MS, 2),
                "confidence": confidence[(position, label)]}
                for position, label in matches]}
            for cue, matches in assigned_contacts(sequence, detected) if cue.label in THREE[1:]]


def measured_rest_slots(sequence, detected):
    return [{"expected": cue.label, "events": [{"label": label,
                "delta_ms": round((position - cue.onset) * signal.HOP * SAMPLE_MS, 2),
                "confidence": float(probability)}
                for position, label, probability in detected if cue.cut <= position <= cue.stop]}
            for cue in sequence.cues if cue.label == "rest"]


def beat_traces(sequence, probabilities, labels=THREE, *, foreign=None):
    """Sample dense scores around each labelled onset, bounded by neighbouring cues."""
    evidence = contact_evidence(probabilities, foreign)
    for i, cue in enumerate(sequence.cues):
        if cue.label not in labels:
            continue
        begin = cue.onset - TRACE_RADIUS
        stop = cue.onset + TRACE_RADIUS + 1
        left = max(begin, CONTEXT - DELAY)
        right = min(stop, len(probabilities) - DELAY)
        if i:
            left = max(left, (sequence.cues[i - 1].onset + cue.onset + 1) // 2)
        if i + 1 < len(sequence.cues):
            right = min(right, (cue.onset + sequence.cues[i + 1].onset + 1) // 2)
        if cue.label == "rest":
            left, right = max(left, cue.cut), min(right, cue.stop + 1)
        if not left <= cue.onset < right:
            continue
        contact = np.zeros((stop - begin, evidence.shape[1]), dtype=np.float32)
        contact[left - begin:right - begin] = evidence[left + DELAY:right + DELAY]
        # Three nearby predictions confirm a peak while retaining scores below the event gate.
        contact[1:-1] = smooth_contact(contact)
        contact[[0, -1]] = 0
        yield {"label": cue.label, "contact_scores": np.round(contact.astype(np.float64), 4).tolist()}


def research_event_model(root):
    from .pocket_event_research import clips

    people = {}
    for participant, label, values, activation, raw, quiet in clips(root):
        trial = Cue(label, activation, activation - 7, activation + 8)
        people.setdefault(participant, []).append(Sequence(values, (trial,), raw, quiet))
    examples = [Session("meta-research", person, tuple(sequences), 0) for person, sequences in people.items()]
    print("Causal event pretraining:", len(examples), "research participants,",
          sum(len(s.sequences) for s in examples), "labelled excerpts.", flush=True)
    return fit(examples, SEED, rotate=True)[0].state_dict()


def evaluate(sessions, retail, pretraining=None, dense_pretraining=None):
    captures = sorted({session.capture for session in sessions})
    if len(captures) < 2:
        raise ValueError("Für die getrennte Prüfung sind mindestens zwei Rohmitschnitte nötig.")
    names = ["conservative", "standard", "sensitive", "local_peak", "rescored", "confirmed"]
    if pretraining is not None:
        names.append("meta_peak")
    if dense_pretraining is not None:
        names.append("meta_direct")
    variants = {name: Counter() for name in names}
    individual = []
    channels = []
    for fold, capture in enumerate(captures):
        train = [s for s in sessions if s.capture != capture]
        training_ids = {s.ident for s in train}
        fitted = fit(train, SEED + fold)
        meta_direct = fit(train, SEED + fold, initial=dense_pretraining) if dense_pretraining is not None else None
        clips = [t for t in retail if t.group in training_ids and t.label in THREE]
        x = np.stack([temporal_features(t.samples) for t in clips])
        y = np.asarray([THREE.index(t.label) for t in clips])
        local_peak = train_tcn(x, y, len(THREE), SEED + fold, augment=True)
        meta_peak = (train_tcn(x, y, len(THREE), SEED + fold, augment=True, initial=pretraining)
                     if pretraining is not None else None)
        for session in [s for s in sessions if s.capture == capture]:
            scores = {name: Counter() for name in variants}
            for sequence in session.sequences:
                probabilities = logits(fitted, sequence.signals)
                for name, threshold, margin in (("conservative", DIRECT_THRESHOLD, DIRECT_MARGIN), ("standard", .52, .14),
                                                ("sensitive", .44, .10)):
                    scores[name].update(score(sequence, list(events(probabilities, threshold, margin))))
                scores["local_peak"].update(score(sequence, peak_events(sequence, local_peak)))
                if meta_peak is not None:
                    scores["meta_peak"].update(score(sequence, peak_events(sequence, meta_peak)))
                for name, result in confirm_events(sequence, probabilities, meta_peak or local_peak).items():
                    scores[name].update(score(sequence, result))
                if meta_direct is not None:
                    hits = list(events(logits(meta_direct, sequence.signals), DIRECT_THRESHOLD, DIRECT_MARGIN))
                    scores["meta_direct"].update(score(sequence, hits))
                    channels.extend({"archive": capture, "session": session.ident, **row}
                                    for row in measured_slots(sequence, hits))
            for name in variants:
                variants[name].update(scores[name])
            row = {"archive": capture, "id": session.ident, "unmatched_cuts": session.unmatched, "scores": scores}
            individual.append(row)
            print(session.ident, dict(scores["standard"]), flush=True)
    return {"protocol": "exact waveform match to historical cuts; one entire retail capture held out per fold",
            "approximate_contact_timing": "activation reconstructed from envelope within an exact copied signal cut",
            "raw_captures": len(captures), "sessions": individual, "total": variants,
            "meta_direct_slots": channels}


def export(fitted, sessions, path, channel_shift=0):
    net, mean, scale = fitted
    scratch = path.with_suffix(".pending")
    with scratch.open("wb") as file:
        np.savez_compressed(file, mean=mean, scale=scale, format="nelloz-pocket-event-v1", channel_shift=channel_shift,
                            **{name: value.detach().numpy() for name, value in net.state_dict().items()})
    model = EventWeights(scratch).streaming()
    sequence = sessions[0].sequences[0].signals[:120]
    expected = logits(fitted, rotate_channels(sequence, channel_shift) if channel_shift else sequence)
    actual = np.asarray([model.push(block) for block in sequence])
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    scratch.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--public-train", type=Path)
    parser.add_argument("--public-dense", action="store_true")
    parser.add_argument("--save-model", type=Path)
    parser.add_argument("--save-meta-model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    sessions = []
    for row in dossiers(args.beat, args.capture):
        try:
            session = prepare(*row)
        except signal.SignalError as error:
            print(f"Skipped {row[1]['session_id']}: {error}", flush=True)
            continue
        print(f"Matched {session.ident}: {sum(len(s.cues) for s in session.sequences)} cuts, "
              f"{session.unmatched} unmatched", flush=True)
        sessions.append(session)
    pretraining = None
    dense_pretraining = None
    if args.public_dense and args.public_train is None:
        parser.error("--public-dense benötigt --public-train.")
    if args.save_meta_model is not None and not args.public_dense:
        parser.error("--save-meta-model benötigt --public-dense.")
    if args.public_train is not None:
        names = meta_train_names(args.public_train, "discrete_gestures")
        paths = [path for path in args.public_train.glob("discrete_gestures*.hdf5") if path.name in names]
        clips = list(public_trials(paths, 8))
        if not clips:
            raise ValueError("Keine offiziellen Meta-Trainingsclips gefunden.")
        values = np.stack([temporal_features(t.samples) for t in clips])
        truth = np.asarray([THREE.index(t.label) for t in clips])
        pretraining = train_tcn(values, truth, len(THREE), SEED, augment=True, rotate=True)[0].state_dict()
        if args.public_dense:
            dense_pretraining = research_event_model(args.public_train)
    payload = evaluate(sessions, local_trials(args.beat), pretraining, dense_pretraining)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    if args.save_model is not None:
        export(fit(sessions, SEED), sessions, args.save_model)
    if args.save_meta_model is not None:
        export(fit(sessions, SEED, initial=dense_pretraining), sessions, args.save_meta_model)


if __name__ == "__main__":
    main()
