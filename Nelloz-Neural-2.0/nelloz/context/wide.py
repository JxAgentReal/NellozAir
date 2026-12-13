"""Reproduce the broad-action holdout and select a more robust model."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .datasets import read_jsonl
from .generalize import MODES, matrix, training_matrix
from .model import Model, observability, softmax
from .models_local import digest, safe_json
from .robust import action_policy, profile_calibration, separate_validation
from .train import SEED, benchmark, calibrate, metrics, partition, train_candidate


def train_wide(dataset, reference, output, progress=print):
    baseline = Model.load(reference)
    classes = [action.value for action in baseline.classes]
    rows = list(read_jsonl(dataset))
    fit, validation, test, novel, _, heldout_apps = partition(rows, SEED)

    def supported(samples):
        return [row for row in samples if row.target.value in classes]

    def labels(samples):
        return np.asarray([classes.index(row.target.value) for row in samples], dtype=int)

    fit = supported(fit)
    selection, temperature, policy = separate_validation(supported(validation), SEED)
    if min(map(len, (fit, selection, temperature, policy))) < 200:
        raise ValueError("Insufficient independent sessions for broad-action validation")
    if set(labels(fit)) != set(range(len(classes))):
        raise ValueError("Missing classes in the training partition")

    views = {name: matrix(selection, name) for name in MODES}
    y = labels(selection)

    def quality(model):
        results = {}
        for name, x in views.items():
            measured = metrics(y, model.probabilities(x), classes, 1.01)
            results[name] = {key: measured[key] for key in ("macro_f1", "accuracy")}
        scores = {name: .65 * result["macro_f1"] + .35 * result["accuracy"]
                  for name, result in results.items()}
        objective = .72 * scores["full"] + .28 * np.mean([scores[name] for name in MODES[1:]])
        return float(objective), results

    configs = [
        ("natural", 90, 31, .05, 24, 1.0, False, False),
        ("balanced", 90, 31, .35, 18, 1.0, False, False),
        ("rare", 105, 31, .68, 10, 1.4, False, True),
        ("deep", 130, 47, .24, 14, 1.4, False, False),
        ("masked-natural", 100, 31, .10, 21, 1.0, True, False),
        ("masked-balanced", 110, 31, .42, 16, 1.2, True, True),
        ("masked-rare", 118, 39, .68, 12, 1.6, True, True),
        ("masked-deep", 145, 47, .28, 17, 1.6, True, False),
    ]
    base_score, base_views = quality(baseline)
    trials = [{"name": "wide-v1", "objective": base_score, "validation": base_views}]
    best = None
    with threadpool_limits(limits=2):
        full, target, weights = training_matrix(fit, classes, False, SEED)
        masked, _, _ = training_matrix(fit, classes, True, SEED)
        for name, iterations, leaves, power, min_leaf, l2, dropout, reweight in configs:
            config = dict(iterations=iterations, leaves=leaves, class_power=power,
                          min_leaf=min_leaf, l2=l2, rate=.085, temporal_stats=True)
            progress(f"Training {name} on {len(fit):,} examples")
            artifact = train_candidate("gbdt", config, masked if dropout else full,
                                       target, classes, SEED, group_weight=weights if reweight else None)
            score, scores = quality(Model(artifact))
            trials.append({"name": name, "config": config, "dropout": dropout,
                           "group_reweight": reweight, "objective": score, "validation": scores})
            progress(f"{name}: validation objective {score:.4f}, full macro F1 {scores['full']['macro_f1']:.4f}")
            if best is None or score > best[0]:
                best = score, name, artifact
        _, selected, weights = best
        x, y_temp, _ = profile_calibration(temperature, classes, SEED)
        weights["temperature"] = calibrate(Model(weights).logits(x), y_temp)
        x, y_policy, policy_views = profile_calibration(policy, classes, SEED + 1)
        cutoffs, details = action_policy(y_policy, Model(weights).probabilities(x), observability(x), classes)
        weights.update(action_thresholds=cutoffs.tolist(), deployment="shadow", version="context-wide-v2",
                       seed=SEED, trained_gesture_sources=["missing"])
        current = Model(weights)
        result = {}
        for split, samples in (("test", test), ("unseen_apps", novel)):
            cohort = supported(samples)
            split_y = labels(cohort)
            data = {"available_examples": len(samples), "unsupported_class_examples": len(samples) - len(cohort)}
            for name in MODES:
                data[name] = {}
                if not cohort:
                    continue
                context = matrix(cohort, name)
                for version, model in (("wide-v1", baseline), ("wide-v2", current)):
                    p = model.probabilities(context)
                    data[name][version] = metrics(split_y, p, classes, model.threshold,
                                                  accepted=model.acceptance(context, p))
            result[split] = data
        performance = {name: benchmark(model, supported(test)) for name, model in
                       (("wide-v1", baseline), ("wide-v2", current))}

    counts = Counter(row.target.value for row in fit)
    report = {"version": "context-wide-v2", "selected": selected, "seed": SEED, "classes": classes,
              "public_examples": len(rows), "training_counts": dict(sorted(counts.items())),
              "input_sha256": digest(dataset), "reference_sha256": digest(reference),
              "held_out_apps": heldout_apps,
              "validation_partition": {"selection": len(selection), "temperature": len(temperature),
                                       "policy": len(policy), "policy_views": dict(policy_views)},
              "trials": trials, "thresholds": details, "evaluation": result, "performance": performance,
              "deployment": "shadow", "real_band_training_examples": 0}
    out = Path(output)
    safe_json(out / "model.json", weights)
    safe_json(out / "report.json", report)
    return report


def blend_wide(dataset, reference, challenger, output):
    baseline = Model.load(reference)
    candidate = Model.load(challenger)
    if (baseline.family != "gbdt" or candidate.family != "gbdt" or
            baseline.classes != candidate.classes or baseline.temporal_stats or
            baseline.affordance is not None or candidate.affordance is not None or
            baseline.decision_features is not None or candidate.decision_features is not None or
            baseline.expects_band_signal or candidate.expects_band_signal):
        raise ValueError("Blend requires matching context-only tree models with an unchanged base feature layout")
    classes = [action.value for action in baseline.classes]
    ids = {action: index for index, action in enumerate(classes)}
    data = list(read_jsonl(dataset))
    _, validation, test, novel, _, _ = partition(data, SEED)

    def supported(samples):
        return [row for row in samples if row.target.value in ids]

    def labels(samples):
        return np.asarray([ids[row.target.value] for row in samples], dtype=int)

    select, temperature, policy = separate_validation(supported(validation), SEED)
    if min(map(len, (select, temperature, policy))) < 200:
        raise ValueError("Insufficient independent sessions for blending and calibration")
    x_select, y_select = matrix(select), labels(select)
    with threadpool_limits(limits=2):
        old_logits = baseline.logits(x_select) / baseline.temperature
        new_logits = candidate.logits(x_select) / candidate.temperature
        trials = []
        for weight in (0., .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.):
            scores = metrics(y_select, softmax((1 - weight) * old_logits + weight * new_logits), classes, 1.01)
            trials.append({"weight": weight, "accuracy": scores["accuracy"], "macro_f1": scores["macro_f1"]})
        accuracy_floor = trials[0]["accuracy"] - .005
        winner = max((trial for trial in trials if trial["accuracy"] >= accuracy_floor),
                     key=lambda trial: (trial["macro_f1"], trial["accuracy"]))
        weight = winner["weight"]
        scales = ((1 - weight) / baseline.temperature, weight / candidate.temperature)
        artifact = json.loads(Path(challenger).read_text(encoding="utf-8"))
        artifact.pop("action_thresholds", None)
        tree_models = (baseline, candidate)
        artifact["trees"] = [
            [[node if node[0] != -1 else [*node[:-1], node[-1] * scale] for node in tree] for tree in iteration]
            for model, scale in zip(tree_models, scales) if scale > 0
            for iteration in model.trees
        ]
        artifact["bias"] = sum(model.bias * scale for model, scale in zip(tree_models, scales)).tolist()
        artifact.update(version="context-wide-blend", temperature=1., deployment="shadow")
        combined = Model(artifact)
        expected = (1 - weight) * old_logits[:64] + weight * new_logits[:64]
        if not np.allclose(combined.logits(x_select[:64]), expected, atol=1e-8):
            raise RuntimeError("Exported blend changes predictions")

        x, y, _ = profile_calibration(temperature, classes, SEED)
        artifact["temperature"] = calibrate(combined.logits(x), y)
        control = json.loads(Path(reference).read_text(encoding="utf-8"))
        control["temperature"] = calibrate(baseline.logits(x), y)
        x, y, _ = profile_calibration(policy, classes, SEED + 1)
        calibrated = Model(artifact)
        cutoffs, details = action_policy(y, calibrated.probabilities(x), observability(x), classes)
        artifact["action_thresholds"] = cutoffs.tolist()
        control_cutoffs, _ = action_policy(y, Model(control).probabilities(x), observability(x), classes)
        control["action_thresholds"] = control_cutoffs.tolist()
        recalibrated_baseline = Model(control)
        combined = Model(artifact)
        evaluation = {}
        control_evaluation = {}
        for name, split in (("test", test), ("unseen_apps", novel)):
            cohort = supported(split)
            evaluation[name], control_evaluation[name] = {}, {}
            for view in MODES:
                if cohort:
                    x = matrix(cohort, view)
                    target = labels(cohort)
                    for model, result in ((combined, evaluation), (recalibrated_baseline, control_evaluation)):
                        p = model.probabilities(x)
                        result[name][view] = metrics(target, p, classes, model.threshold,
                                                     accepted=model.acceptance(x, p))
        performance = benchmark(combined, supported(test))
    report = {"version": artifact["version"], "classes": classes, "input_sha256": digest(dataset),
              "component_sha256": [digest(reference), digest(challenger)], "selected": winner,
              "validation_accuracy_floor": accuracy_floor, "trials": trials, "thresholds": details,
              "evaluation": evaluation, "recalibrated_baseline": control_evaluation,
              "performance": performance, "deployment": "shadow"}
    out = Path(output)
    safe_json(out / "model-blend.json", artifact)
    safe_json(out / "report-blend.json", report)
    return report
