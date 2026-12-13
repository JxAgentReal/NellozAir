"""Fit and independently calibrate models without tuning on either test set."""
from collections import Counter
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .datasets import opaque, read_jsonl
from .generalize import MODES, matrix, split_transfer, training_matrix
from .model import Model, observability, softmax
from .models_local import DEFAULT_MODEL, GENERALIZED_MODEL, digest, safe_json
from .schema import Action
from .train import SEED, benchmark, calibrate, lower_bound, metrics, train_candidate


MIN_VALIDATION_WIN = 120
MIN_PRECISION = .99
MIN_WILSON = .98
THRESHOLDS = np.array([.50, .60, .70, .80, .85, .90, .92, .94, .95, .96, .97, .98, .99, .995, .999])


def action_policy(y, probs, groups, classes):
    """Choose one cutoff per predicted class and missing-feature regime."""
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    cutoffs = np.full((4, len(classes)), 1.01)
    details = {}
    for group in range(4):
        counts = {}
        for label, name in enumerate(classes):
            eligible = (groups == group) & (predicted == label)
            for threshold in THRESHOLDS:
                used = eligible & (confidence >= threshold)
                total = int(used.sum())
                if total < MIN_VALIDATION_WIN:
                    break
                correct = int((y[used] == label).sum())
                bound = lower_bound(correct, total)
                if correct / total >= MIN_PRECISION and bound >= MIN_WILSON:
                    cutoffs[group, label] = threshold
                    counts[name] = {"accepted": total, "correct": correct, "precision_lower_95": bound}
                    break
        details[str(group)] = counts
    return cutoffs, details


def separate_validation(items, seed):
    # Keep whole sessions together. These sets serve distinct purposes.
    by_user = {}
    for item in items:
        by_user.setdefault(item.user_id or item.session_id, set()).add(item.session_id)
    destinations = {}
    for user, sessions in by_user.items():
        ordered = sorted(sessions, key=lambda val: opaque(f"{seed}/v3/validation/{user}/{val}"))
        for i, session in enumerate(ordered):
            destinations[session] = (0, 0, 1, 2, 2)[i % 5]
    return tuple([item for item in items if destinations[item.session_id] == i] for i in range(3))


def evaluate(model, rows):
    classes = [a.value for a in model.classes]
    rows = [row for row in rows if row.target.value in classes]
    if not rows:
        return {}
    y = np.asarray([classes.index(row.target.value) for row in rows], dtype=int)
    outcome = {}
    for view in MODES:
        x = matrix(rows, view)
        p = model.probabilities(x)
        outcome[view] = metrics(y, p, classes, model.threshold, accepted=model.acceptance(x, p))
    return outcome


def profile_calibration(rows, classes, seed):
    # Assign just one view to each real validation event. Repeated masked
    # copies would inflate the sample count used to select precision cutoffs.
    group = [opaque(f"{seed}/eligibility/{row.session_id}/{row.timestamp}/{row.target}") for row in rows]
    divides = [int(value[:8], 16) % 100 for value in group]
    view = [MODES[0 if i < 65 else 1 if i < 80 else 2 if i < 93 else 3] for i in divides]
    base = matrix(rows)
    for mode in MODES[1:]:
        chosen = np.flatnonzero([choice == mode for choice in view])
        if len(chosen):
            base[chosen] = matrix([rows[i] for i in chosen], mode)
    return base, np.asarray([classes.index(row.target.value) for row in rows], dtype=int), Counter(view)


def validation_score(model, rows):
    result = evaluate(model, rows)
    # Select for full-coverage prediction quality. Rejection cannot improve
    # this objective.
    def score(data):
        return .72 * data["accuracy"] + .28 * data["macro_f1"]
    score_all = .60 * score(result["full"]) + .40 * np.mean([score(result[view]) for view in MODES[1:]])
    return float(score_all), result


def run(reference, expanded, output, seed=SEED, progress=print):
    files = [Path(reference), Path(expanded)]
    base = Model.load(GENERALIZED_MODEL)
    classes = [a.value for a in base.classes]
    parts = split_transfer(*(list(read_jsonl(path)) for path in files), seed)
    old_train, old_val, old_test, old_novel, extra_train, extra_val, extra_test, extra_novel, _ = parts

    def keep(rows):
        return [row for row in rows if row.target.value in classes]

    fit = keep(old_train + extra_train)
    selection, temperature_data, thresholds_data = separate_validation(keep(old_val + extra_val), seed)
    if min(map(len, (fit, selection, temperature_data, thresholds_data))) < 200:
        raise ValueError("Insufficient independent Windows sessions for model selection and calibration")
    trials = []
    with threadpool_limits(limits=1):
        plain, y, groups = training_matrix(fit, classes, False, seed)
        masked, _, _ = training_matrix(fit, classes, True, seed)
        candidates = [
            ("compact", masked, groups, 48, 19, .40, .12, 22, .9, True),
            ("temporal-balanced", masked, groups, 80, 31, .45, .11, 24, .95, True),
            ("temporal-natural", masked, None, 80, 31, .10, .11, 28, .95, True),
            ("temporal-natural-compact", masked, None, 54, 23, .10, .12, 28, .95, True),
            ("temporal-deep", masked, groups, 110, 39, .24, .10, 30, 1.3, True),
            ("plain-deep", plain, groups, 110, 39, .24, .10, 30, 1.3, True),
            ("plain-regularized", plain, None, 75, 29, .20, .11, 34, 1.8, False),
        ]
        best = None
        for name, x, weight, iterations, leaves, class_power, rate, min_leaf, l2, temporal in candidates:
            config = dict(iterations=iterations, leaves=leaves, temporal_stats=temporal, class_power=class_power,
                          rate=rate, min_leaf=min_leaf, l2=l2)
            progress(f"Training {name} with {len(x):,} Windows examples.")
            artifact = train_candidate("gbdt", config, x, y, classes, seed, group_weight=weight)
            model = Model(artifact)
            score, report = validation_score(model, selection)
            trials.append({"name": name, "config": config, "selection_objective": score,
                           "selection_views": {view: {metric: values[metric] for metric in ("accuracy", "macro_f1")}
                                               for view, values in report.items()}})
            if best is None or score > best[0]:
                best = (score, name, artifact)
        _, selected, weights = best
        before_cal = Model(weights)
        temp_x, temp_y, temp_views = profile_calibration(temperature_data, classes, seed)
        weights["temperature"] = calibrate(before_cal.logits(temp_x), temp_y)
        gate_x, gate_y, gate_views = profile_calibration(thresholds_data, classes, seed + 1)
        temperature_model = Model(weights)
        cutoffs, details = action_policy(gate_y, temperature_model.probabilities(gate_x), observability(gate_x), classes)
        weights.update(action_thresholds=cutoffs.tolist(), deployment="shadow", version="context-v3",
                       seed=seed, trained_gesture_sources=["missing"])
        current = Model(weights)
        legacy = Model.load(DEFAULT_MODEL)
        scopes = {"frozen_test": old_test, "frozen_unseen_apps": old_novel,
                  "additional_test_sessions": extra_test, "additional_unseen_app_sessions": extra_novel}
        evaluation = {key: {"v1": evaluate(legacy, value), "v2": evaluate(base, value), "v3": evaluate(current, value)}
                      for key, value in scopes.items()}
        perf = benchmark(current, keep(old_test))
    report = {"version": "context-v3", "deployment": "shadow", "selected": selected, "seed": seed,
              "classes": classes, "training_examples": len(fit), "input_sha256": [digest(path) for path in files],
              "partition": {"selection": len(selection), "temperature": len(temperature_data),
                            "thresholds": len(thresholds_data), "temperature_views": dict(temp_views),
                            "threshold_views": dict(gate_views)},
              "thresholds": details, "trials": trials, "evaluation": evaluation, "performance": perf,
              "real_band_training_examples": 0, "band_metrics": None}
    out = Path(output)
    safe_json(out / "model.json", weights)
    safe_json(out / "report.json", report)
    return report
