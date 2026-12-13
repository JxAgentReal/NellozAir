"""Compare robust intent models with frozen, person- and application-disjoint evaluation."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .datasets import read_jsonl
from .deskforge import fit as fit_deskforge
from .encoder import WIDTH, encode
from .model import Model, softmax
from .models_local import DEFAULT_MODEL, digest, safe_json
from .schema import ROLES
from .train import SEED, benchmark, calibrate, coverage_threshold, metrics, partition, train_candidate


MULTIPLIER = 20
MODES = ("full", "no_hover", "cold_start", "sparse")


def event_key(row):
    return row.source_dataset, row.session_id, row.timestamp, row.target


def missing_view(context, view):
    if view == "no_hover":
        return replace(context, hovered_element_type="unknown", cursor_x=None, cursor_y=None)
    if view == "cold_start":
        return replace(context, interaction_history=(), elapsed=None)
    if view == "sparse":
        return replace(context, hovered_element_type="unknown", cursor_x=None, cursor_y=None,
                       selection_state="unknown", available_actions=(), interaction_history=(), elapsed=None)
    return context


def matrix(rows, view="full"):
    return np.asarray([encode(missing_view(row.context, view), row.gesture) for row in rows],
                      dtype=np.float32).reshape((-1, WIDTH))


def training_matrix(rows, classes, dropout, seed):
    x = matrix(rows)
    labels = np.asarray([classes.index(row.target.value) for row in rows], dtype=int)
    groups = [(row.user_id, row.app_id, row.target.value) for row in rows]
    sizes = Counter(groups)
    weights = np.asarray([max(.35, min(2., (60 / sizes[group]) ** .25)) for group in groups])
    if dropout:
        rng = np.random.default_rng(seed)
        assignments = rng.choice(MODES, len(rows), p=(.62, .13, .14, .11))
        for i, view in enumerate(assignments):
            if view != "full":
                x[i] = encode(missing_view(rows[i].context, view), rows[i].gesture)
    return x, labels, weights


def split_transfer(reference_rows, expanded_rows, seed):
    training, validation, test, novel, _, original_apps = partition(reference_rows, seed)
    person = [set(row.user_id or row.session_id for row in items) for items in (training, validation, test + novel)]
    if any(person[a] & person[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Original user folds overlap")
    keys = {event_key(row) for row in reference_rows}
    dropped_same = 0
    holdout = set(original_apps)
    extra_train, extra_valid, extra_test, extra_novel = [], [], [], []
    for row in expanded_rows:
        key = event_key(row)
        if key in keys:
            dropped_same += 1
            continue
        keys.add(key)
        group = row.user_id or row.session_id
        if group in person[0] and row.app_id not in holdout:
            extra_train.append(row)
        elif group in person[1] and row.app_id not in holdout:
            extra_valid.append(row)
        elif group in person[2]:
            (extra_novel if row.app_id in holdout else extra_test).append(row)
    return training, validation, test, novel, extra_train, extra_valid, extra_test, extra_novel, dropped_same


def evaluate(model, rows):
    classes = [item.value for item in model.classes]
    clean = [row for row in rows if row.target.value in classes]
    y = np.asarray([classes.index(row.target.value) for row in clean], dtype=int)
    return {view: metrics(y, model.probabilities(matrix(clean, view)), classes, model.threshold)
            for view in MODES} if len(y) else {}


def compact(report):
    return {key: value for key, value in report.items() if key != "confusion_matrix"}


def run(reference, expanded, output, *, aux_directory=None, skip_aux=False, seed=SEED, progress=print):
    reference, expanded, output = map(Path, (reference, expanded, output))
    frozen, candidate = list(read_jsonl(reference)), list(read_jsonl(expanded))
    original_model = Model.load(DEFAULT_MODEL)
    classes = [item.value for item in original_model.classes]
    (old_train, old_val, old_test, old_novel, extra_train, extra_val,
     extra_test, extra_novel, duplicates) = split_transfer(frozen, candidate, seed)

    def supported(rows):
        return [row for row in rows if row.target.value in classes]

    training = supported(old_train + extra_train)
    validation = supported(old_val + extra_val)
    if not training or not validation or any(not any(r.target.value == name for r in training) for name in classes):
        raise ValueError("Training/validation split cannot support the frozen model class set")
    auxiliary = None
    if not skip_aux:
        auxiliary = fit_deskforge(aux_directory or output / "cache")
        safe_json(output / "deskforge.json", auxiliary)
    prior = np.asarray([auxiliary["role_prior"][role] for role in ROLES], dtype=np.float32) if auxiliary else None
    xv = {view: matrix(validation, view) for view in MODES}
    yv = np.asarray([classes.index(row.target.value) for row in validation], dtype=int)
    trials = []
    best_with_aux = None
    best_without_aux = None
    with threadpool_limits(limits=1):
        plain, yt, weights = training_matrix(training, classes, False, seed)
        masked, _, _ = training_matrix(training, classes, True, seed)
        grid = [
            ("expanded", plain, None, None, 58, 23),
            ("group_balanced", plain, weights, None, 58, 23),
            ("robust", masked, weights, None, 65, 27),
            ("robust_compact", masked, weights, None, 36, 15),
        ]
        if prior is not None:
            grid += [("affordance", masked, weights, prior, 65, 27),
                     ("affordance_compact", masked, weights, prior, 36, 15)]
        best = None
        for name, x, weight, aff, iterations, leaves in grid:
            progress(f"Training {name}: {len(x):,} unique supervised Windows examples.")
            model = train_candidate("gbdt", {"iterations": iterations, "leaves": leaves}, x, yt, classes, seed,
                                    group_weight=weight, affordance=aff)
            infer = Model(model)
            logits = {view: infer.logits(values) for view, values in xv.items()}
            # Calibrate on a pool of full and unavailable-feature observations.
            model["temperature"] = calibrate(np.vstack([logits[view] for view in MODES]), np.tile(yv, len(MODES)))
            probs = {view: softmax(vals / model["temperature"]) for view, vals in logits.items()}
            model["threshold"] = coverage_threshold(np.tile(yv, len(MODES)),
                                                    np.vstack([probs[view] for view in MODES]))
            results = {view: compact(metrics(yv, vals, classes, model["threshold"])) for view, vals in probs.items()}
            mean_shift = sum(results[view]["macro_f1"] for view in MODES[1:]) / (len(MODES) - 1)
            objective = .55 * results["full"]["macro_f1"] + .45 * mean_shift
            rank = (objective, min(result["macro_f1"] for result in results.values()),
                    results["full"]["coverage"])
            trials.append({"name": name, "iterations": iterations, "leaves": leaves, "robust_objective": objective,
                           "validation": results})
            if best is None or rank > best[0]:
                best = rank, name, model
            if aff is not None and (best_with_aux is None or rank > best_with_aux[0]):
                best_with_aux = rank, name, model
            if aff is None and (best_without_aux is None or rank > best_without_aux[0]):
                best_without_aux = rank, name, model
        _, selected, weights = best
        weights["deployment"] = "shadow"
        weights["trained_gesture_sources"] = ["missing"]
        weights["seed"] = seed
        weights["version"] = "context-v2"
        model = Model(weights)
        scopes = {"frozen_test": old_test, "frozen_unseen_apps": old_novel,
                  "additional_test_sessions": extra_test, "additional_unseen_app_sessions": extra_novel}
        results = {scope: {"available_rows": len(items), "v1": evaluate(original_model, items), "v2": evaluate(model, items)}
                   for scope, items in scopes.items()}
        for label, item in (("deskforge", best_with_aux), ("windows_only", best_without_aux)):
            if item is not None:
                for scope, rows in scopes.items():
                    results[scope][label] = (results[scope]["v2"] if item[1] == selected
                                             else evaluate(Model(item[2]), rows))
        perf = benchmark(model, supported(old_test))
    safe_json(output / "model.json", weights)
    alternatives = {}
    for label, item in (("deskforge", best_with_aux), ("windows_only", best_without_aux)):
        if item is None:
            continue
        _, name, alternate = item
        alternate.update(deployment="shadow", trained_gesture_sources=["missing"], seed=seed, version="context-v2")
        filename = f"model-{label}.json"
        safe_json(output / filename, alternate)
        alternatives[label] = {"candidate": name, "file": filename}
    aux_n = auxiliary["train_examples"] if auxiliary else 0
    distinct_windows = len({event_key(row) for row in [*frozen, *candidate]})
    outcome = {"seed": seed, "selected": selected, "deployment": "shadow", "classes": classes,
               "data": {"original_windows": len(frozen), "expanded_windows": len(candidate),
                        "unique_windows": distinct_windows, "cross_export_duplicates": duplicates,
                        "supervised_train_windows": len(training), "supervised_validation_windows": len(validation),
                        "deskforge_auxiliary_train": aux_n,
                        "separate_training_examples_combined": len(training) + aux_n,
                        "v2_used_deskforge": "hover_affordance" in weights,
                        "desired_examples": len(frozen) * MULTIPLIER,
                        "reference_sha256": digest(reference), "expanded_sha256": digest(expanded)},
               "trials": trials, "alternatives": alternatives, "evaluation": results, "performance": perf, "band_metrics": None}
    safe_json(output / "report.json", outcome)
    return outcome
