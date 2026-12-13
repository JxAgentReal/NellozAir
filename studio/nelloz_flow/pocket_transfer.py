"""Compare Meta gesture pretraining on held-out retail captures."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from . import signal
from .pocket_bench import SEED, THREE, aggregate, export_model, local_trials, predict_tcn, public_trials, train_tcn
from .pocket_continuous import causal_peak_events, dossiers, scan, score
from .pocket_peak import CONSERVATIVE_THRESHOLD
from .pocket_signal import temporal_features
from .transfer_meta_data import meta_train_names


VARIANTS = ("local_only", "meta_finetuned", "meta_encoder_frozen")


def arrays(trials):
    features = np.stack([temporal_features(trial.samples) for trial in trials])
    target = np.asarray([THREE.index(trial.label) for trial in trials])
    return features, target


def train_variant(name, trials, seed, pretrained):
    x, y = arrays(trials)
    return train_tcn(x, y, len(THREE), seed, augment=True,
                     initial=None if name == "local_only" else pretrained,
                     frozen=name == "meta_encoder_frozen")


def run(public, public_test, capture, beat, output, weights):
    names = meta_train_names(public, "discrete_gestures")
    training_files = [path for path in public.glob("discrete_gestures*.hdf5") if path.name in names]
    if not training_files:
        raise ValueError("Für Meta-Pretraining fehlen offizielle Trainingsaufnahmen.")
    if any(path.name in names for path in public_test):
        raise ValueError("Der Meta-Test enthält eine offizielle Trainingsaufnahme.")
    public_train = list(public_trials(training_files, 8))
    print(f"Meta pretraining {len(training_files)} files, {len(public_train)} windows", flush=True)
    x, y = arrays(public_train)
    pretrained_model = train_tcn(x, y, len(THREE), SEED, augment=True, rotate=True)
    weights_before_ft = pretrained_model[0].state_dict()
    native = None
    if public_test:
        research = list(public_trials(public_test, 8))
        xx, yy = arrays(research)
        groups = np.asarray([t.group for t in research])
        estimated = predict_tcn(pretrained_model, xx).argmax(axis=1)
        native = aggregate(yy, estimated, groups, THREE)
        del research, xx, yy, groups, estimated
        print(f"Official held-out study bands accuracy {native['accuracy']:.3f}", flush=True)
    retail = [t for t in local_trials(beat) if t.label in THREE]
    sets = list(dossiers(beat, capture))
    all_groups = sorted({entry[0] for entry in sets})
    session_reports = {key: [] for key in VARIANTS}
    for i, held_file in enumerate(all_groups):
        held_sessions = [row for row in sets if row[0] == held_file]
        held = {row[1]["session_id"] for row in held_sessions}
        train = [t for t in retail if t.group not in held]
        trained = {name: train_variant(name, train, SEED + i, weights_before_ft) for name in VARIANTS}
        for path, doc, start, end in held_sessions:
            frames = list(scan(path, start - 1650, end + 1150))
            try:
                rest = signal.select_span(frames, start - 1300, start - 250).samples
            except signal.SignalError:
                continue
            targets = sorted(doc["trials"], key=lambda t: t["start_ms"])
            for name, model in trained.items():
                events = causal_peak_events(frames, rest, start, model, CONSERVATIVE_THRESHOLD)
                session_reports[name].append({"id": doc["session_id"], **score(targets, events)})
            print(f"Finished {doc['session_id']} in all three variants", flush=True)
    results = {}
    for name, sessions in session_reports.items():
        counts = sum((Counter(row["events_in_cued_windows"]) for row in sessions), Counter())
        expected = sum((Counter(row["labels"]) for row in sessions), Counter())
        results[name] = {"expected": dict(expected), "measures": dict(counts), "sessions": sessions}
    payload = {"public_pretraining_users": sorted({trial.group for trial in public_train}),
               "public_pretraining_windows": len(public_train),
               "public_heldout_windows": native,
               "retail_strata": "historical user Beat; one complete raw capture out; posture unspecified",
               "retail_holdout_captures": len(all_groups), "variants": results}
    pending = output.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(output)
    if weights:
        fitted = train_variant("meta_finetuned", retail, SEED, weights_before_ft)
        export_model(retail, weights, THREE, fitted,
                     {"source": "official Meta gesture pretraining followed by local retuning",
                      "augmentation": True, "research_train_users": payload["public_pretraining_users"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public-train", type=Path, required=True)
    parser.add_argument("--public-test", type=Path, nargs="*", default=[])
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--beat", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args.public_train, args.public_test, args.capture, args.beat, args.output, args.save_model)


if __name__ == "__main__":
    main()
