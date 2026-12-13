"""Measure little-shot calibration using a past round and later unseen sessions."""

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import signal
from .pocket_bench import SEED
from .pocket_clocked import TRACE_RADIUS, WINDOW_RADIUS, beat_likelihoods
from .pocket_continuous import dossiers
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, THREE, rotate_channels
from .pocket_events import (SAMPLE_MS, assigned_contacts, beat_traces, events, fit, logits, measured_rest_slots, measured_slots, prepare,
                            research_event_model, score, supervision)


TIMING_VARIANTS = {
    "125ms": (8, 8),
    "156ms": (10, 10),
    "188ms": (12, 12),
    "219ms": (14, 14),
    "250ms": (16, 16),
    "same_finger_188ms": (8, 12),
    "same_finger_219ms": (8, 14),
    "same_finger_250ms": (8, 16),
}


def examples(sessions, labels=THREE):
    features, targets = zip(*(item for session in sessions for seq in session.sequences
                              for item in supervision(seq, labels)), strict=True)
    return np.stack(features), np.stack(targets)


def first_labelled(session, count, labels=THREE):
    covered = Counter()
    sequences = []
    for sequence in session.sequences:
        # Restrict supervision to the selected calibration cues.
        selected = tuple(cue for cue in sequence.cues if cue.label in labels)
        for cue in selected:
            if covered[cue.label] >= count:
                continue
            isolated = replace(sequence, cues=(cue,))
            if supervision(isolated, labels):
                sequences.append(isolated)
                covered[cue.label] += 1
        if all(covered[label] == count for label in labels):
            return replace(session, sequences=tuple(sequences))
    raise ValueError(f"{session.ident}: zu wenige gelabelte Kalibrierkontakte")


def adapt(fitted, calibration, original, seed, top_layer, labels=THREE):
    base, mean, scale = fitted
    network = deepcopy(base).train().requires_grad_(False)
    network.head.requires_grad_(True)
    rate = .003
    if top_layer:
        network.layers[-1].requires_grad_(True)
        rate = .001
    torch.manual_seed(seed)
    cx, cy = examples([calibration], labels)
    sx, sy = original
    xx = torch.from_numpy((cx - mean) / scale)
    yy = torch.from_numpy(cy)
    old_x = torch.from_numpy((sx - mean) / scale)
    old_y = torch.from_numpy(sy)
    weight = torch.tensor([.45] + [1.] * (len(labels) - 1))
    learn = [parameter for parameter in network.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(learn, lr=rate, weight_decay=.025)
    for _ in range(36):
        indexes = torch.randint(len(old_x), (len(xx),))
        optimizer.zero_grad()
        current = nn.functional.cross_entropy(network(xx + .07 * torch.randn_like(xx)), yy, weight=weight)
        past = nn.functional.cross_entropy(network(old_x[indexes]), old_y[indexes], weight=weight)
        (.72 * current + .28 * past).backward()
        optimizer.step()
    return network.eval(), mean, scale


def align_sequence(sequence, shift):
    return replace(sequence, signals=rotate_channels(sequence.signals, shift)) if shift else sequence


def select_rotation(fitted, calibration):
    scores = {}
    for shift in (0, 1, -1, 2, -2, 3, -3, 4):
        windows = []
        targets = []
        predictions = {}
        for sequence in calibration.sequences:
            key = id(sequence.signals)
            if key not in predictions:
                predictions[key] = logits(fitted, rotate_channels(sequence.signals, shift))
            for trace in beat_traces(sequence, predictions[key]):
                offset = TRACE_RADIUS
                windows.append(trace["contact_scores"][offset - WINDOW_RADIUS:offset + WINDOW_RADIUS + 1])
                targets.append(THREE.index(trace["label"]))
        if not windows:
            raise ValueError("Für die Kanalkalibrierung fehlen zeitlich zugeordnete Signale.")
        likelihoods = beat_likelihoods(np.asarray(windows, dtype=np.float32))
        scores[shift] = float(np.log(likelihoods[np.arange(len(targets)), targets]).mean())
    # Keep the original mapping when a rotation barely changes the calibration scores.
    best = max(scores, key=scores.get)
    return (best if scores[best] > scores[0] + .10 else 0), scores


def rapid_contacts(sequence, detected):
    counts = Counter()
    previous = None
    for cue, candidates in assigned_contacts(sequence, detected):
        if previous is not None and cue.label in THREE[1:] and previous.label in THREE[1:]:
            delta = (cue.onset - previous.onset) * signal.HOP * SAMPLE_MS
            if delta <= 425:
                split = "repeated" if previous.label == cue.label else "alternating"
                counts[split + "_contacts"] += 1
                if candidates:
                    hit = min(candidates, key=lambda event: abs(event[0] - cue.onset))
                    counts[split + "_correct"] += int(hit[1] == cue.label)
        previous = cue
    return counts


def evaluate(captures, pretrained, timing=False, dense_beats=False, channel_alignment=False):
    strategies = ("base", "head_4", "head_8", "top_4", "top_8")
    if channel_alignment:
        strategies = (*strategies, "aligned_4")
    total = {name: Counter() for name in strategies}
    details = []
    timing_models = ("base", "head_4")
    timing_totals = {name: {rule: Counter() for rule in TIMING_VARIANTS} for name in timing_models}
    timing_sessions = []
    timing_slots = {name: [] for name in timing_models}
    traces = {name: [] for name in (*timing_models, "aligned_4") if name in strategies}
    alignments = {}
    for i, current in enumerate(sorted(captures)):
        recent = captures[current]
        if len(recent) < 2:
            continue
        training = [session for key, group in captures.items() if key != current for session in group]
        source = examples(training)
        fitted = fit(training, SEED + i, initial=pretrained)
        warmup = recent[0]
        calibrated = {count: first_labelled(warmup, count) for count in (4, 8)}
        models = {"base": fitted}
        for count, calibration in calibrated.items():
            models[f"head_{count}"] = adapt(fitted, calibration, source, SEED + i, top_layer=False)
            models[f"top_{count}"] = adapt(fitted, calibration, source, SEED + i, top_layer=True)
        rotation = 0
        if channel_alignment:
            short = calibrated[4]
            rotation, alignment_scores = select_rotation(fitted, short)
            alignments[current] = {"rotation": rotation, "calibration_log_scores": alignment_scores}
            aligned = replace(short, sequences=tuple(align_sequence(seq, rotation) for seq in short.sequences))
            models["aligned_4"] = adapt(fitted, aligned, source, SEED + i, top_layer=False) if rotation else models["head_4"]
        for session in recent[1:]:
            scores = {name: Counter() for name in strategies}
            compared = {name: {rule: Counter() for rule in TIMING_VARIANTS} for name in timing_models} if timing else {}
            for name, model in models.items():
                for sequence in session.sequences:
                    model_sequence = align_sequence(sequence, rotation) if name == "aligned_4" else sequence
                    confidence = logits(model, model_sequence.signals)
                    hits = list(events(confidence, DIRECT_THRESHOLD, DIRECT_MARGIN))
                    scores[name].update(score(sequence, hits))
                    if name in compared:
                        for rule, (gap, repeat) in TIMING_VARIANTS.items():
                            selected = hits if rule == "125ms" else list(events(
                                confidence, DIRECT_THRESHOLD, DIRECT_MARGIN, minimum_gap=gap, same_finger_gap=repeat))
                            compared[name][rule].update(score(sequence, selected))
                            compared[name][rule].update(rapid_contacts(sequence, selected))
                            if rule == "219ms":
                                timing_slots[name].extend(
                                    {"archive": current, "session": session.ident, **row}
                                    for row in [*measured_slots(sequence, selected), *measured_rest_slots(sequence, selected)])
                    if dense_beats and name in traces:
                        traces[name].extend({"archive": current, "session": session.ident, **row}
                                            for row in beat_traces(sequence, confidence))
                total[name].update(scores[name])
            details.append({"archive": current, "calibration_session": warmup.ident, "test_session": session.ident,
                            "counts": scores})
            print(session.ident, {name: scores[name]["correct"] for name in strategies}, flush=True)
            if timing:
                for name, rules in compared.items():
                    for rule, stats in rules.items():
                        timing_totals[name][rule].update(stats)
                timing_sessions.append({"session": session.ident, "counts": compared})
    result = {"protocol": "base trained on other archives; earliest whole round reserved to calibrate; "
                        "same later rounds, fixed thresholds, no later labels used in adaptation",
            "archives": len(captures), "calibration_examples_per_class": (4, 8), "scores": total, "sessions": details}
    if timing:
        result["timing"] = {"interval_profiles": TIMING_VARIANTS, "rapid_reference_max_ms": 425,
                            "counts": timing_totals, "sessions": timing_sessions, "slots_219ms": timing_slots}
    if dense_beats:
        result["dense_beats"] = traces
    if channel_alignment:
        result["channel_alignment"] = alignments
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--beat", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--public-train", type=Path)
    parser.add_argument("--timing", action="store_true")
    parser.add_argument("--dense-beats", action="store_true")
    parser.add_argument("--channel-alignment", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    captures = {}
    for path, doc, start, end in sorted(dossiers(args.beat, args.capture), key=lambda row: row[2]):
        try:
            session = prepare(path, doc, start, end)
        except signal.SignalError:
            continue
        captures.setdefault(session.capture, []).append(session)
    if len(captures) < 2:
        raise ValueError("Für die Kalibrierungsprüfung fehlen getrennte Aufnahmen.")
    pretraining = research_event_model(args.public_train) if args.public_train else None
    payload = evaluate(captures, pretraining, args.timing, args.dense_beats, args.channel_alignment)
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
