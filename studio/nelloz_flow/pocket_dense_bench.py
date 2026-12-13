"""Replay held-out dense sEMG scores for a four-beat command."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import pocket_code
from .pocket_clocked import (CLOCKED_CODES, GATE_SCORES, MIN_SYMBOL_SUPPORT, STEP_MS, SYMBOLS, TRACE_RADIUS, WINDOW_RADIUS,
                             beat_likelihoods, foreign_beats, phrase_entries, rank_phrases, select_phrases)


TRIALS = 4800
BEATS_PER_SECOND = 3.3
EVENT_JITTER_MS = (0, 50, 100)


def groups(traces, labels):
    archives = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in traces:
        archives[row["archive"]][row["session"]][row["label"]].append(row["contact_scores"])
    archives = {archive: [{label: np.asarray(rows[label], dtype=np.float32) for label in labels}
                          for rows in sessions.values() if all(label in rows for label in labels)]
                for archive, sessions in archives.items()}
    if not archives or any(not sessions for sessions in archives.values()):
        raise ValueError("Für dieses Replay fehlen zusammengehörige Ruhe- und Kontaktbeispiele.")
    return archives


def draw(expected, selected_sessions, sessions, rng, labels=SYMBOLS):
    result = np.empty((*expected.shape, *sessions[0]["rest"].shape[1:]), dtype=np.float32)
    for index, session in enumerate(sessions):
        for mark, label in enumerate(labels):
            mask = (selected_sessions == index)[:, None] & (expected == mark)
            source = session[label]
            result[mask] = source[rng.integers(len(source), size=int(mask.sum()))]
    return result


def windows(traces, shifts):
    center = TRACE_RADIUS - shifts[..., None]
    indexes = center + np.arange(-WINDOW_RADIUS, WINDOW_RADIUS + 1)
    return np.take_along_axis(traces, indexes[..., None], axis=-2)


def summarize(expected, actual, idle_out, word_lengths):
    correct = actual == expected
    written = actual >= 0
    mistakes = written & ~correct
    elapsed = len(expected) * len(CLOCKED_CODES[0]) / BEATS_PER_SECOND
    return {"trials": len(expected), "correct": int(correct.sum()), "wrong": int(mistakes.sum()),
            "rejected": int((~written).sum()), "idle_outputs": int((idle_out >= 0).sum()),
            "precision": float(correct.sum() / written.sum()) if written.any() else None,
            "correct_fraction": float(correct.mean()),
            "simulated_correct_text_wpm": {lang: float(lengths[expected[correct]].sum()) * 60 / elapsed
                                           for lang, lengths in word_lengths.items()}}


def evaluate(inputs, *, extra_symbols=()):
    labels = (*SYMBOLS, *extra_symbols)
    num_phrases = len(CLOCKED_CODES) - 2
    word_lengths = {lang: np.asarray([len(pocket_code.words(entry["text"])) for entry in phrase_entries(lang)])
                    for lang in pocket_code.SPRINT}
    models = {}
    for name, traces in inputs["dense_beats"].items():
        separate = {}
        for archive, sessions in groups(traces, labels).items():
            rng = np.random.default_rng(7551)
            references = rng.integers(num_phrases, size=TRIALS)
            expected = np.asarray(CLOCKED_CODES)[references]
            which_session = rng.integers(len(sessions), size=TRIALS)
            observed = draw(expected, which_session, sessions, rng, labels)
            idle = draw(np.zeros_like(expected), which_session, sessions, rng, labels)
            idle_window = windows(idle, np.zeros_like(expected))
            idle_rank = rank_phrases(beat_likelihoods(idle_window))
            idle_veto = foreign_beats(idle_window).any(axis=-1)
            if extra_symbols:
                # Replace one beat by a known different finger from the same labelled round.
                affected = (np.arange(TRIALS), rng.integers(expected.shape[1], size=TRIALS))
                intruded = expected.copy()
                intruded[affected] = rng.integers(len(SYMBOLS), len(labels), size=TRIALS)
                replacement = draw(intruded, which_session, sessions, rng, labels)
                interfering = observed.copy()
                interfering[affected] = replacement[affected]
            separate[archive] = {}
            for jitter_ms in EVENT_JITTER_MS:
                tilt = rng.uniform(-1, 1, size=expected.shape)
                shifts = np.rint(tilt * (jitter_ms / STEP_MS)).astype(int) * (expected > 0)
                intended_window = windows(observed, shifts)
                choices = rank_phrases(beat_likelihoods(intended_window))
                intended_veto = foreign_beats(intended_window).any(axis=-1)
                if extra_symbols:
                    intruded_window = windows(interfering, shifts)
                    corrupted = rank_phrases(beat_likelihoods(intruded_window))
                    intrusion_veto = foreign_beats(intruded_window).any(axis=-1)
                thresholds = {}
                for threshold in GATE_SCORES:
                    row = summarize(references, select_phrases(choices, threshold, intended_veto),
                                    select_phrases(idle_rank, threshold, idle_veto), word_lengths)
                    if extra_symbols:
                        leaks = select_phrases(corrupted, threshold, intrusion_veto) >= 0
                        row.update(foreign_trials=TRIALS, foreign_accepted=int(leaks.sum()))
                    thresholds[str(threshold)] = row
                separate[archive][str(jitter_ms)] = thresholds
        models[name] = separate
    return {
        "protocol": "Exploratory replay from six labelled rounds in two separate archives; each block uses one round "
                    "and the six longest phrases. Added synthetic uniform event shifts, centred at annotated onsets. "
                    "No continuous overlap, interaction time, correction, experimental clock phase or walking.",
        "beat_rate": BEATS_PER_SECOND,
        "minimum_symbol_support": MIN_SYMBOL_SUPPORT,
        "window_radius_ms": WINDOW_RADIUS * STEP_MS,
        "intruding_symbols": extra_symbols,
        "models": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(json.loads(args.traces.read_text(encoding="utf-8")))
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
