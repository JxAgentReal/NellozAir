"""Fit the continuation model to verified Meta recordings and local H-start labels."""

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
import zlib
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from .model import ctc_candidates
from .prompts import ANCHOR_PLAN
from .transfer import Backbone, FLOW_CHARS, FlowHead, adapt_wrist, atomic_save, ctc_loss
from .transfer_meta_data import fetch, meta_train_names


IDS = {char: i for i, char in enumerate(FLOW_CHARS)}
DIRECTIONS = ("in", "out", "up", "down")


def extract_emg(data, clocks, start, end):
    a, b = np.searchsorted(clocks, (start, end))
    if b - a < 220:
        return None
    emg = data[a:b]["emg"]
    return emg if np.isfinite(emg).all() else None


def handwriting(root):
    wanted = meta_train_names(root, "handwriting")
    for path in sorted(root.glob("handwriting_*.hdf5")):
        if path.name not in wanted:
            continue
        prompts = pd.read_hdf(path, "prompts")
        stages = pd.read_hdf(path, "stages")
        clean = stages[stages["name"].isin(("words", "phrases", "characters_with_digits"))]
        with h5py.File(path) as file:
            data = file["data"]
            clocks = data.fields("time")[:]
            for entry in prompts.itertuples():
                if not ((clean["start"] <= entry.start) & (clean["end"] >= entry.end)).any():
                    continue
                label = unicodedata.normalize("NFC", str(entry.prompt).strip().lower())
                if not re.fullmatch(r"[a-z]+(?: [a-z]+)*", label) or not .3 <= entry.end - entry.start <= 12:
                    continue
                samples = extract_emg(data, clocks, entry.start, entry.end)
                if samples is not None:
                    yield samples, label, wanted[path.name]


def gestures(root):
    wanted = meta_train_names(root, "discrete_gestures")
    for path in sorted(root.glob("discrete_gestures_*.hdf5")):
        if path.name not in wanted:
            continue
        entries = pd.read_hdf(path, "prompts")
        stages = pd.read_hdf(path, "stages")
        isolated = stages[stages["name"].str.startswith("thumb_swipes_static_")]
        with h5py.File(path) as file:
            data = file["data"]
            clocks = data.fields("time")[:]
            for entry in entries.itertuples():
                if not ((isolated["start"] <= entry.time) & (isolated["end"] >= entry.time)).any():
                    continue
                match = re.fullmatch(r"thumb_(in|out|up|down)", str(entry.name).lower())
                if not match:
                    continue
                samples = extract_emg(data, clocks, entry.time-.25, entry.time+.75)
                if samples is not None:
                    yield samples, match[1], wanted[path.name]


def local_h(root):
    path = root.parent / "nelloz-training" / "flow" / "recordings.sqlite3"
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        return db.execute(
            "SELECT takes.role,word,spelling,rate,samples FROM takes JOIN sessions ON sessions.id=takes.session "
            "WHERE plan_version=? AND takes.mode='swipe' ORDER BY saved_ms, takes.id", (ANCHOR_PLAN,)
        ).fetchall()


@torch.no_grad()
def featurize(network, samples, hz, adc=False):
    x = torch.from_numpy(adapt_wrist(samples, hz, adc)).unsqueeze(0)
    return network(x)


def fit_ctc(head, cache, epochs, lr):
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    rng = np.random.default_rng(42)
    for epoch in range(epochs):
        losses = []
        for i in rng.permutation(len(cache)):
            features, label, _ = cache[i]
            loss = ctc_loss(head(features), [IDS[c] for c in label], blank=0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.detach()))
        print(f"CTC epoch {epoch+1}/{epochs}: {np.mean(losses):.4f}", flush=True)


def fit_gestures(head, cache):
    classifier = nn.Linear(768, len(DIRECTIONS))
    opt = torch.optim.AdamW([*head.adapter.parameters(), *classifier.parameters()], lr=5e-5)
    for _ in range(2):
        for features, label, _ in cache:
            pooled = (features + head.adapter(features)).mean(dim=0)
            loss = F.cross_entropy(classifier(pooled), torch.tensor([DIRECTIONS.index(label)]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()


@torch.no_grad()
def measure(head, tests):
    first = two = exact = in_beam = 0
    for features, label, _ in tests:
        alternatives = ctc_candidates(head(features)[:, 0].numpy())
        first += bool(alternatives and alternatives[0].startswith(label[:1]))
        two += bool(alternatives and alternatives[0].startswith(label[:2]))
        exact += bool(alternatives and alternatives[0] == label)
        in_beam += label in alternatives
    return {"n": len(tests), "first": first, "first_two": two, "exact": exact, "in_beam": in_beam}


def run(root, pilot=False):
    torch.manual_seed(42)
    network = Backbone(root / "reference")
    native = root / "emg2qwerty-continued.pt"
    if not pilot:
        from .transfer_native import training_ids

        checkpoint = torch.load(native, map_location="cpu", weights_only=True)
        if set(checkpoint["completed"]) != training_ids(root / "reference" / "generic.yaml"):
            raise ValueError("Der vollständige emg2qwerty-Trainingssplit wurde noch nicht verarbeitet.")
        network.load_state_dict(checkpoint["model"])
        fetch(root, "handwriting", 2)
        if not fetch(root, "discrete_gestures", 1):
            fetch(root, "discrete_gestures", 1, "full_data.tar")
    else:
        network.load_published(root / "generic.ckpt")
    network.eval().requires_grad_(False)
    head = FlowHead(network.native)
    suffix = "pilot" if pilot else "full"
    hw = [(featurize(network, signal, 2000), label, user) for signal, label, user in handwriting(root)]
    if not hw:
        raise ValueError("Keine passenden offiziellen Handschriftaufnahmen vorhanden.")
    print(f"Selected {len(hw)} handwriting prompts from {len({x[2] for x in hw})} train participants.", flush=True)
    fit_ctc(head, hw, 3, 5e-4)
    dg = [(featurize(network, signal, 2000), label, user) for signal, label, user in gestures(root)]
    if dg:
        fit_gestures(head, dg)
    print(f"Selected {len(dg)} direction-labelled swipes.", flush=True)
    meta = {"handwriting": len(hw), "handwriting_participants": len({x[2] for x in hw}),
            "swipes": len(dg), "swipe_labels": dict(Counter(x[1] for x in dg))}
    atomic_save({"backbone": network.state_dict(), "head": head.state_dict(), "meta": meta}, root / f"meta-transfer-{suffix}.pt")

    learning, testing = [], []
    rows = local_h(root)
    has_external_test = any(row["role"] == "test" for row in rows)
    for row in rows:
        key = row["word"]
        group = hashlib.blake2s(key.encode(), digest_size=1).digest()[0] % 5 == 0
        holdout = row["role"] == "test" or (not has_external_test and group)
        samples = np.frombuffer(zlib.decompress(row["samples"]), dtype="<u2").reshape(-1, 8)
        record = (featurize(network, samples, row["rate"], True), row["spelling"], key)
        (testing if holdout else learning).append(record)
    if len(learning) < 12:
        raise ValueError("Weniger als zwölf H-Aufnahmen für die Anpassung verfügbar.")
    print(f"H-start: {len(learning)} train, {len(testing)} held out.", flush=True)
    before = measure(head, testing)
    fit_ctc(head, learning, 6, 8e-4)
    after = measure(head, testing)
    report = {"scope": suffix, "meta": meta, "h_train": len(learning),
              "h_before": before, "h_after": after, "official_h_test": has_external_test}
    atomic_save({"backbone": network.state_dict(), "head": head.state_dict(), "report": report},
                root / f"flow-h-transfer-{suffix}.pt")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    run(args.root.resolve(), pilot=args.pilot)
