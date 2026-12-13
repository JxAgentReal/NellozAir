from collections import Counter
import gc
import math
from pathlib import Path
import time

import numpy as np
import psutil
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from .datasets import opaque, read_jsonl
from .decision_features import DecisionFeatures
from .encoder import SCHEMA_VERSION, encode
from .fusion_train import fit_fusion
from .model import Model, affordance_features, baseline, softmax, temporal_features, temporal_projection
from .models_local import safe_json
from .schema import Action


SEED = 74217
TARGET = .99
MIN_ACCEPTED = 100


def partition(samples, seed):
    users = sorted({sample.user_id or sample.session_id for sample in samples},
                   key=lambda item: opaque(f"{seed}/{item}"))
    if len(users) < 5:
        raise ValueError("At least five independent users or sessions are needed")
    first, second = max(1, int(len(users) * .60)), int(len(users) * .80)
    buckets = {user: 0 if i < first else 1 if i < second else 2 for i, user in enumerate(users)}
    by_user = [[], [], []]
    for row in samples:
        by_user[buckets[row.user_id or row.session_id]].append(row)
    # Reserve some apps completely, and score them only on held-out users.
    apps = Counter(row.app_id for row in samples if row.app_id)
    candidates = sorted((app for app, count in apps.items() if count >= 150),
                        key=lambda app: opaque(f"{seed}/app/{app}"))
    heldout_apps = set(candidates[:max(1, len(candidates) // 5)]) if len(candidates) >= 5 else set()
    novel = [row for row in by_user[2] if row.app_id in heldout_apps]
    fitting = [[row for row in part if row.app_id not in heldout_apps] for part in by_user]
    return (*fitting, novel, users, sorted(heldout_apps))


def lower_bound(wins, total):
    if not total:
        return 0.
    z = 1.959963984540054
    rate = wins / total
    margin = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    return (rate + z * z / (2 * total) - margin) / (1 + z * z / total)


def metrics(y, probabilities, classes, threshold, *, accepted=None):
    if len(y) == 0:
        return None
    best = np.argmax(probabilities, axis=1)
    confidence = probabilities[np.arange(len(y)), best]
    correct = best == y
    mask = confidence >= threshold if accepted is None else accepted
    operational = mask & (best != classes.index(Action.NONE.value)) if Action.NONE.value in classes else mask
    none = y == classes.index(Action.NONE.value) if Action.NONE.value in classes else np.zeros(len(y), dtype=bool)
    ece = 0.
    for j in range(10):
        indexes = (confidence >= j / 10) & (confidence < (j + 1) / 10 if j != 9 else confidence <= 1)
        if indexes.any():
            ece += float(indexes.mean() * abs(correct[indexes].mean() - confidence[indexes].mean()))
    count = int(mask.sum())
    matched = int(correct[mask].sum())
    action_count = int(operational.sum())
    action_matched = int(correct[operational].sum())
    return {"examples": len(y), "accuracy": float(correct.mean()),
            "macro_f1": float(f1_score(y, best, average="macro", zero_division=0)),
            "macro_recall": float(np.mean([(best[y == k] == k).mean() for k in np.unique(y)])),
            "ece": ece, "accepted": count, "precision_accepted": matched / count if count else None,
            "precision_95pct_lower": lower_bound(matched, count),
            "coverage": float(mask.mean()), "rejection_rate": 1 - float(mask.mean()),
            "accepted_action_suggestions": action_count,
            "precision_action_suggestions": action_matched / action_count if action_count else None,
            "precision_action_suggestions_95pct_lower": lower_bound(action_matched, action_count),
            "false_activation_rate": float(operational[none].mean()) if none.any() else None,
            "confusion_matrix": confusion_matrix(y, best, labels=list(range(len(classes)))).tolist()}


def calibrate(logits, y):
    temperatures = (.4, .55, .7, .85, 1., 1.2, 1.45, 1.75, 2.2, 2.8, 3.5)
    def loss(temp):
        return -np.log(softmax(logits / temp)[np.arange(len(y)), y].clip(1e-12)).mean()
    return min(temperatures, key=loss)


def coverage_threshold(y, probs):
    best = probs.argmax(axis=1)
    scores = probs.max(axis=1)
    for threshold in np.linspace(.50, 1, 101):
        accepted = scores >= threshold
        if accepted.sum() >= MIN_ACCEPTED and (best[accepted] == y[accepted]).mean() >= TARGET:
            return float(threshold)
    return 1.01


def train_candidate(family, config, x, y, classes, seed, *, group_weight=None, affordance=None, decision_features=None):
    artifact = {"schema": SCHEMA_VERSION, "family": family, "classes": classes,
                "temperature": 1., "threshold": 1.01}
    if family == "gbdt":
        weights = np.bincount(y, minlength=len(classes))
        sample_weight = (len(y) / (len(classes) * np.maximum(weights[y], 1))) ** config.get("class_power", .5)
        if group_weight is not None:
            sample_weight *= group_weight
        fit_x = x
        if affordance is not None:
            artifact["hover_affordance"] = affordance.tolist()
            fit_x = affordance_features(x, affordance)
        if config.get("temporal_stats", False):
            artifact["temporal_stats"] = True
            fit_x = temporal_features(fit_x)
        if decision_features is not None:
            artifact["decision_features"] = decision_features
            fit_x = DecisionFeatures(decision_features).append(fit_x)
        estimator = HistGradientBoostingClassifier(max_iter=config["iterations"], max_leaf_nodes=config["leaves"],
                                                   learning_rate=config.get("rate", .14),
                                                   l2_regularization=config.get("l2", .6), random_state=seed,
                                                   early_stopping=False, min_samples_leaf=config.get("min_leaf", 18))
        estimator.fit(fit_x, y, sample_weight=sample_weight)
        artifact["bias"] = estimator._baseline_prediction.ravel().tolist()
        artifact["trees"] = [[[
            [-1, 0., 0, 0, False, float(n["value"])] if n["is_leaf"] else
            [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]),
             bool(n["missing_go_to_left"]), 0.] for n in predictor.nodes
        ] for predictor in iteration] for iteration in estimator._predictors]
        exported = Model(artifact).probabilities(x[:64])
        if not np.allclose(exported, estimator.predict_proba(fit_x[:64]), atol=1e-6):
            raise RuntimeError("Exported tree predictions differ from the trained model.")
    elif family == "gated":
        artifact["fusion"] = fit_fusion(x, y, len(classes), config["width"][0], config["alpha"], seed)
    else:
        if family == "temporal":
            x = x @ temporal_projection()
        counts = np.bincount(y, minlength=len(classes))
        weights = np.sqrt(len(y) / (len(classes) * np.maximum(counts[y], 1))).astype(np.float32)
        estimator = MLPClassifier(hidden_layer_sizes=config["width"], activation="relu", solver="adam",
                                  alpha=config["alpha"], max_iter=40, batch_size=256, random_state=seed,
                                  learning_rate_init=.003, early_stopping=False, n_iter_no_change=6)
        estimator.fit(x, y, sample_weight=weights)
        artifact["layers"] = [[w.tolist(), b.tolist()] for w, b in zip(estimator.coefs_, estimator.intercepts_)]
    return artifact


def benchmark(model, rows):
    if not rows:
        return {}
    proc = psutil.Process()
    gc.collect()
    rss = proc.memory_info().rss
    before = proc.cpu_times()
    spans = []
    encoded_spans = []
    begin = time.perf_counter_ns()
    for i in range(500):
        item = rows[i % len(rows)]
        t0 = time.perf_counter_ns()
        values = encode(item.context, item.gesture)
        t1 = time.perf_counter_ns()
        model.probabilities([values])
        t2 = time.perf_counter_ns()
        spans.append((t2 - t1) / 1e6)
        encoded_spans.append((t2 - t0) / 1e6)
    cpu = proc.cpu_times()
    cpu_seconds = cpu.user + cpu.system - before.user - before.system
    elapsed = (time.perf_counter_ns() - begin) / 1e9
    percentiles = (50, 95, 99)
    return {"calls": len(spans), "model_ms": dict(zip(percentiles, np.percentile(spans, percentiles).tolist())),
            "encode_and_model_ms": dict(zip(percentiles, np.percentile(encoded_spans, percentiles).tolist())),
            "process_cpu_percent_of_one_core_during_burst": round(100 * cpu_seconds / elapsed, 2),
            "process_rss_mib": rss / 1024**2, "os_capture_and_hardware_e2e_ms": None,
            "task_speed_vs_legacy": None}


def train(dataset, out_dir, *, personal=None, seed=SEED, fast=False, progress=print):
    public = list(read_jsonl(dataset))
    train_rows, validation, test, novel, users, apps = partition(public, seed)
    personal_rows = list(read_jsonl(personal)) if personal else []
    # Personal samples may adapt a version, but cannot certify its activation.
    # Held-out public data are never added back into optimization.
    fit_personal = [row for row in personal_rows if row.gesture.source == "real_band"
                    and row.label_quality in {"confirmed", "corrected"}]
    personal_ids = sorted({row.session_id for row in fit_personal}, key=lambda item: opaque(f"{seed}/personal/{item}"))
    personal_train_ids = set(personal_ids[:max(0, len(personal_ids) - 2)])
    adapt_rows = [row for row in fit_personal if row.session_id in personal_train_ids]
    real_test = [row for row in fit_personal if row.session_id not in personal_train_ids]
    train_rows += adapt_rows
    supported = {action for action, count in Counter(row.target.value for row in train_rows).items() if count >= 12}
    classes = sorted(supported)
    if len(classes) < 2:
        raise ValueError("At least two action classes with twelve samples are needed.")
    ids = {action: k for k, action in enumerate(classes)}

    def arrays(rows):
        resolved = [row for row in rows if row.target.value in ids]
        data = np.asarray([encode(row.context, row.gesture) for row in resolved], dtype=np.float32)
        return data, np.asarray([ids[row.target.value] for row in resolved], dtype=int), resolved

    xt, yt, training = arrays(train_rows)
    xv, yv, valid = arrays(validation)
    if len(xv) == 0:
        raise ValueError("Validation split has no supported classes")
    configs = {
        "gbdt": [{"iterations": 32, "leaves": 15}, {"iterations": 58, "leaves": 23}],
        "mlp": [{"width": [32], "alpha": .02}, {"width": [48, 24], "alpha": .015}],
        "gated": [{"width": [32], "alpha": .01}, {"width": [48, 24], "alpha": .025}],
        "temporal": [{"width": [24], "alpha": .02}, {"width": [48, 24], "alpha": .02}],
    }
    cached = {}
    trials = []
    learning = []
    with threadpool_limits(limits=1):
        for family, options in configs.items():
            for config in options[:1] if fast else options:
                progress(f"Training {family} {config} ({len(xt)} examples)")
                artifact = train_candidate(family, config, xt, yt, classes, seed)
                logits = Model(artifact).logits(xv)
                artifact["temperature"] = calibrate(logits, yv)
                probs = softmax(logits / artifact["temperature"])
                artifact["threshold"] = coverage_threshold(yv, probs)
                summary = metrics(yv, probs, classes, artifact["threshold"])
                summary.pop("confusion_matrix")
                score = (summary["coverage"], summary["macro_f1"], -summary["ece"])
                trials.append({"family": family, "config": config, "validation": summary})
                if family not in cached or score > cached[family][0]:
                    cached[family] = (score, artifact, config)
        winner = max(cached, key=lambda family: cached[family][0])
        _, selected, config = cached[winner]
        for fraction in (.25, .50, 1.) if not fast else (1.,):
            rng = np.random.default_rng(seed)
            portion = (np.sort(np.concatenate([rng.choice(np.flatnonzero(yt == k),
                        max(1, int((yt == k).sum() * fraction)), replace=False) for k in np.unique(yt)]))
                       if fraction < 1 else np.arange(len(yt)))
            model = (selected if fraction == 1 else train_candidate(winner, config, xt[portion], yt[portion], classes, seed))
            summary = metrics(yv, Model(model).probabilities(xv), classes, model["threshold"])
            learning.append({"fraction": fraction, "examples": len(portion),
                             "macro_f1": summary["macro_f1"], "accuracy": summary["accuracy"]})
        evaluation = {}
        for split, rows in (("test", test), ("unseen_apps", novel), ("personal_heldout", real_test)):
            x, y, rest = arrays(rows)
            data = {"available_examples": len(rows), "unsupported_class_examples": len(rows) - len(y)}
            if len(y):
                base = [baseline(item.context, item.gesture).value for item in rest]
                indexes = [ids.get(label, ids.get(Action.NONE.value, 0)) for label in base]
                data["rules"] = metrics(y, np.eye(len(classes))[indexes], classes, 1)
                for family, (_, artifact, _) in cached.items():
                    data[family] = metrics(y, Model(artifact).probabilities(x), classes, artifact["threshold"])
            evaluation[split] = data
        perf = benchmark(Model(selected), test)
    selected["deployment"] = "shadow"
    selected["trained_gesture_sources"] = sorted({row.gesture.source for row in training})
    selected["personal_train_sessions"] = sorted(opaque(row) for row in personal_train_ids)
    selected["seed"] = seed
    out = Path(out_dir)
    safe_json(out / "model.json", selected)
    for family, (_, artifact, _) in cached.items():
        safe_json(out / f"model-{family}.json", artifact)
    report = {"seed": seed, "selected": winner, "classes": classes, "precision_target": TARGET,
              "public_examples": len(public), "training_examples": len(training), "validation_examples": len(valid),
              "train_users": len({row.user_id for row in train_rows if row.user_id}),
              "validation_users": len({row.user_id for row in validation if row.user_id}),
              "test_users": len({row.user_id for row in test if row.user_id}), "user_group_count": len(users),
              "held_out_apps": apps, "personal_adaptation_examples": len(adapt_rows),
              "personal_heldout_examples": len(real_test), "trials": trials, "learning_curves": learning,
              "evaluation": evaluation, "performance": perf, "deployment": "shadow",
              "band_recognition_accuracy": None, "configuration": {"fast": fast, "target_coverage_min_n": MIN_ACCEPTED}}
    safe_json(out / "report.json", report)
    return report
