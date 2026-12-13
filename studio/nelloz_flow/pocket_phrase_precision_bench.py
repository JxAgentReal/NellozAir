"""Compare how two-finger phrase decoders handle ambiguous sEMG beats."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from . import pocket_code, pocket_rhythm as rhythm
from .pocket_clock_phase_bench import read_span, trace
from .pocket_clocked import (CLOCKED_CODES, CLOCKED_TRIAL_THRESHOLD, STEP_MS, SYMBOLS, beat_likelihoods,
                             phrase_entries, rank_phrases, select_phrases)
from .pocket_dense_bench import draw, groups, windows
from .pocket_event_signal import EventWeights


PRIMARY = "pocket-direct-meta-sprint.npz"
SECONDARY = "pocket-direct-sprint.npz"
PHRASES = len(phrase_entries("de"))
SCORE = CLOCKED_TRIAL_THRESHOLD
SIM_TRIALS = 4800
BEATS = 4
TARGETS = np.asarray(CLOCKED_CODES[:PHRASES])


def simultaneous_likelihood(window):
    """Keep the two finger scores from the same time and conserve contact probability."""
    activity = window.sum(axis=-1)
    position = activity.argmax(axis=-1)
    picked = np.take_along_axis(window, position[..., None, None], axis=-2)[..., 0, :]
    silence = 1 - picked.sum(axis=-1, keepdims=True)
    weights = np.maximum(.001, np.concatenate((silence, picked), axis=-1))
    return weights / weights.sum(axis=-1, keepdims=True)


def allowed(ranked, threshold=SCORE):
    chosen = select_phrases(ranked, threshold)
    return np.where(chosen < PHRASES, chosen, -1)


def candidates(primary, secondary):
    a = beat_likelihoods(primary)
    b = beat_likelihoods(secondary)
    main_rank = rank_phrases(a)
    other_rank = rank_phrases(b)
    main = allowed(main_rank)
    other = allowed(other_rank)
    agreeing = (main == other_rank[0]) & (other_rank[1] >= .65)
    # A relative phrase score can be confident while one required beat is weak.
    code = TARGETS[np.maximum(main, 0)]
    required = np.take_along_axis(a, code[..., None], axis=-1)[..., 0]
    evidence = (required >= np.where(code == 0, .45, .55)).all(axis=-1)
    return {
        "meta_current": main,
        "second_current": other,
        "same_time": allowed(rank_phrases(simultaneous_likelihood(primary))),
        "mean_evidence": allowed(rank_phrases((a + b) / 2)),
        "agreeing_detectors": np.where(agreeing, main, -1),
        "both_accept": np.where(main == other, main, -1),
        "absolute_beat_support": np.where(evidence, main, -1),
    }


def counts(expected, selected, durations, lengths):
    matches = selected == expected
    valid = selected >= 0
    correct = int(matches.sum())
    return {"trials": len(expected), "correct": correct, "wrong": int((valid & ~matches).sum()),
            "rejected": int((~valid).sum()), "accepted_precision": correct / int(valid.sum()) if valid.any() else None,
            "correct_text_words": int(lengths[expected][matches].sum()), "seconds": float(durations)}


def live_replay(root):
    path = root / "pocket.sqlite3"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("SELECT id,pattern,posture,interval,start_ms,raw,report FROM rhythm_trials "
                          "WHERE (pattern LIKE 'phrase-%' OR pattern LIKE 'guided-phrase-%') "
                          "AND raw IS NOT NULL AND report IS NOT NULL "
                          "ORDER BY start_ms,id").fetchall()
    if not rows:
        raise ValueError("Keine abgeschlossene Vierertakt-Aufnahme vorhanden.")
    models = [EventWeights(root / name) for name in (PRIMARY, SECONDARY)]
    by_kind = defaultdict(list)
    reports = []
    for ident, pattern, posture, interval, first, raw, saved in rows:
        cues, _, blocks = rhythm.scheduled(pattern, ident)
        language = rhythm.text_language(pattern) if blocks else pattern.split("-")[1]
        lengths = np.asarray([len(pocket_code.words(row["text"])) for row in phrase_entries(language)])
        expected = np.asarray([CLOCKED_CODES.index(tuple(map(SYMBOLS.index, cues[i:i + BEATS])))
                               for i in range(0, len(cues), BEATS)])
        stamps = [first + i * interval for i in range(len(cues))]
        span = read_span(first, raw)
        inputs = [rhythm.contact_windows(stamps, trace(span, first, model)[0], span.start_ms)
                  for model in models]
        chosen = candidates(*(item.reshape(-1, BEATS, *item.shape[1:]) for item in inputs))
        # Verify that both control arms reproduce the saved runtime output, with reserved codes treated as silence.
        original = json.loads(saved)["scores"]
        model_verified = {}
        for variant, name in (("meta_current", "direct_meta"), ("second_current", "direct")):
            baseline = original.get(name, {}).get("clocked")
            if baseline is not None:
                decisions = [row["selected"] for row in baseline["candidates"]]
                studio = np.asarray([i if i is not None and i < PHRASES else -1 for i in decisions])
                model_verified[variant] = bool(np.array_equal(studio, chosen[variant]))
        duration = len(cues) * interval / 1000
        if pattern in rhythm.GUIDED_CLOCKED_TEXT:
            kind = "guided_text"
        else:
            kind = "from_memory" if blocks else "with_finger_cues"
        scores = {name: counts(expected, value, duration, lengths) for name, value in chosen.items()}
        by_kind[kind].append(scores)
        reports.append({"id": ident, "pattern": pattern, "posture": posture, "interval_ms": interval,
                        "kind": kind, "control_matches_studio": model_verified, "scores": scores,
                        "expected_ids": expected.tolist(),
                        "selected_ids": {name: value.tolist() for name, value in chosen.items()}})
    totals = {}
    for kind, trials in by_kind.items():
        rows = {}
        for name in trials[0]:
            merged = {key: sum(trial[name][key] for trial in trials) for key in
                      ("trials", "correct", "wrong", "rejected", "correct_text_words", "seconds")}
            accepted = merged["correct"] + merged["wrong"]
            merged["accepted_precision"] = merged["correct"] / accepted if accepted else None
            if kind in ("from_memory", "guided_text"):
                merged["correct_text_words_per_minute"] = merged["correct_text_words"] * 60 / merged["seconds"]
            rows[name] = merged
        totals[kind] = rows
    return {"totals": totals, "recordings": reports,
            "checkpoint_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                  for name in (PRIMARY, SECONDARY)}}


def held_window_stress(inputs):
    traces = inputs["dense_beats"]
    paired = []
    for primary, secondary in zip(traces["base"], traces["head_4"], strict=True):
        if any(primary[key] != secondary[key] for key in ("archive", "session", "label")):
            raise ValueError("Die eingefrorenen Modellspuren gehören zu unterschiedlichen Fenstern.")
        values = np.concatenate((primary["contact_scores"], secondary["contact_scores"]), axis=-1)
        paired.append({**primary, "contact_scores": values})
    lengths = np.asarray([len(pocket_code.words(row["text"])) for row in phrase_entries("de")])
    results = {}
    for archive, sessions in groups(paired, SYMBOLS).items():
        rng = np.random.default_rng(7551)
        expected = rng.integers(PHRASES, size=SIM_TRIALS)
        symbols = TARGETS[expected]
        selected = rng.integers(len(sessions), size=SIM_TRIALS)
        observed = draw(symbols, selected, sessions, rng)
        quiet = draw(np.zeros_like(symbols), selected, sessions, rng)
        silence_windows = windows(quiet, np.zeros_like(symbols))
        idle = candidates(silence_windows[..., :2], silence_windows[..., 2:])
        variants = {}
        for jitter in (0, 50, 90):
            shift = np.rint(rng.uniform(-1, 1, size=symbols.shape) * jitter / STEP_MS).astype(int) * (symbols > 0)
            marked = windows(observed, shift)
            scores = candidates(marked[..., :2], marked[..., 2:])
            variants[str(jitter)] = {
                name: {**counts(expected, value, SIM_TRIALS * BEATS / 3.3, lengths),
                       "false_phrases_in_idle": int((idle[name] >= 0).sum())}
                for name, value in scores.items()
            }
        results[archive] = {"rounds": len(sessions), "variants": variants}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive_path = args.root / "benchmark-dense-beat-input.json"
    payload = {
        "real": live_replay(args.root),
        "stress_replay": held_window_stress(json.loads(archive_path.read_text(encoding="utf-8"))),
        "stress_traces_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
        "protocol": "Fixed settings across real completed runs. The phrase prompts never enter model predictions. "
                    "Practiced with finger cues and from-memory trials are reported separately. Reserved codes "
                    "compete but cannot produce text. Stress replays combine measured held-out windows from one round "
                    "per phrase, with artificial timing jitter. Its second trace uses the short-calibrated head of "
                    "the base model. The real replay uses the independent local detector as its second model. "
                    "Stress estimates are distinct from the continuously recorded trial results.",
    }
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)
    for kind, modes in payload["real"]["totals"].items():
        print(kind, {name: [row["correct"], row["wrong"], row["rejected"]] for name, row in modes.items()})
