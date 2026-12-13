"""Fit a small action classifier on public rows and frozen d1 context features."""
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .datasets import read_jsonl
from .decision_features import FEATURE_COUNT, keys
from .encoder import ACTIONS
from .generalize import MODES, matrix, training_matrix
from .model import Model, observability
from .models_local import ROBUST_MODEL, digest, safe_json
from .robust import action_policy, profile_calibration, separate_validation
from .schema import ROLES
from .train import SEED, benchmark, calibrate, metrics, partition, train_candidate


MODEL_ID = "LiquidAI/d1-2B-ONNX"
REVISION = "2fd61486312020c30a1e3aa5aa677424672b2b37"
DECODER_HASH = "e72031f1b00e3273e286b4125d1b58c20b59c7e031bd791796277e0fab65b14b"


def d1_features(x, model_dir, progress=print):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    directory = Path(model_dir)
    graph = directory / "onnx/decoder_q4.onnx"
    weights = graph.with_suffix(".onnx_data")
    if digest(weights) != DECODER_HASH:
        raise ValueError(f"{MODEL_ID} weights do not match the pinned revision")
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    hidden = config["text_config"]["hidden_size"]
    empty_media = np.empty((0, hidden), dtype=np.float32)
    scenarios = Counter(map(tuple, keys(x).tolist()))
    selected = sorted({key for key, _ in scenarios.most_common(160)}
                      | {(focus, 0, action) for focus, _, action in scenarios if focus == 0}
                      | {(0, 0, 0)})
    requested = []
    for focus, hover, action in selected:
        previous = ACTIONS[action - 1].replace("_", " ") if action else "unavailable"
        requested.append(f"Desktop state. Keyboard focus: {ROLES[focus]}. "
                         f"Pointer over: {ROLES[hover]}. Most recent action: {previous}.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    session = ort.InferenceSession(str(graph), sess_options=options, providers=["CPUExecutionProvider"])
    vectors = []
    durations = []
    for i, prompt in enumerate(requested):
        ids = np.asarray([[config["bos_token_id"], *tokenizer.encode(prompt, add_special_tokens=False).ids]],
                         dtype=np.int64)
        start = time.perf_counter()
        state, = session.run(["hidden_states"], {
            "input_ids": ids, "attention_mask": np.ones_like(ids),
            "position_ids": np.arange(ids.shape[1], dtype=np.int64)[None, :],
            "image_features": empty_media, "video_features": empty_media,
            "question_ids": np.full_like(ids, -1), "slot_positions": np.array([ids.shape[1] - 1], dtype=np.int64),
        })
        durations.append((time.perf_counter() - start) * 1000)
        vectors.append(state[0, -1])
        if (i + 1) % 25 == 0:
            progress(f"d1: {i + 1}/{len(requested)} context representations extracted")
    if len(vectors) < FEATURE_COUNT:
        raise ValueError("Insufficient independent contexts for d1 projection")
    reduced = PCA(n_components=FEATURE_COUNT, random_state=SEED).fit_transform(vectors)
    entries = [[*key, vector.tolist()] for key, vector in zip(selected, reduced)]
    return entries, {"contexts": len(entries), "decoder_ms_p95": float(np.percentile(durations[1:], 95))}


def compare(model, rows):
    classes = [action.value for action in model.classes]
    chosen = [row for row in rows if row.target.value in classes]
    y = np.asarray([classes.index(row.target.value) for row in chosen], dtype=int)
    result = {}
    if chosen:
        for mode in MODES:
            x = matrix(chosen, mode)
            p = model.probabilities(x)
            result[mode] = metrics(y, p, classes, model.threshold, accepted=model.acceptance(x, p))
    return result


def compare_shared(models, rows):
    shared = set.intersection(*(set(model.classes) for model in models.values()))
    cohort = [row for row in rows if row.target in shared]
    if not cohort:
        return {}
    x = matrix(cohort)
    y = [row.target.value for row in cohort]
    result = {}
    for name, model in models.items():
        predicted = [model.classes[i].value for i in model.probabilities(x).argmax(axis=1)]
        result[name] = {"examples": len(cohort), "accuracy": float(np.mean(np.asarray(y) == predicted)),
                        "macro_f1": float(f1_score(y, predicted, labels=sorted(shared), average="macro", zero_division=0))}
    return result


def train_decision(dataset, model_dir, reference, output, progress=print):
    reference = Model.load(reference)
    shipped_v3 = Model.load(ROBUST_MODEL)
    classes = [action.value for action in reference.classes]
    public = list(read_jsonl(dataset))
    training, validation, test, novel, _, _ = partition(public, SEED)
    fit = [row for row in training if row.target.value in classes]
    selection, temperature, policy = separate_validation(
        [row for row in validation if row.target.value in classes], SEED)
    if min(map(len, (fit, selection, temperature, policy))) < 200:
        raise ValueError("Insufficient independent sessions for decision model calibration")
    x_fit, y_fit, _ = training_matrix(fit, classes, False, SEED)
    out = Path(output)
    signature = {"data": digest(dataset), "decoder": DECODER_HASH, "revision": REVISION, "classes": classes}
    cache = Path(model_dir) / "decision-features.json"
    cached = json.loads(cache.read_text(encoding="utf-8")) if cache.is_file() else {}
    if cached.get("source") == signature:
        entries, backbone = cached["entries"], cached["backbone"]
    else:
        entries, backbone = d1_features(x_fit, model_dir, progress)
        safe_json(cache, {"source": signature, "entries": entries, "backbone": backbone})
    config = {"iterations": 52, "leaves": 23, "class_power": .27, "min_leaf": 19,
              "l2": 1.3, "temporal_stats": True}
    models = {"wide-v1": reference, "v3": shipped_v3}
    calibration = {}
    with threadpool_limits(limits=2):
        for name, features in (("matched-control", None), ("d1", entries)):
            progress(f"Training {name} on {len(fit):,} examples")
            artifact = train_candidate("gbdt", config, x_fit, y_fit, classes, SEED, decision_features=features)
            x, y, _ = profile_calibration(temperature, classes, SEED)
            artifact["temperature"] = calibrate(Model(artifact).logits(x), y)
            x, y, _ = profile_calibration(policy, classes, SEED + 1)
            cutoffs, details = action_policy(y, Model(artifact).probabilities(x), observability(x), classes)
            artifact.update(action_thresholds=cutoffs.tolist(), deployment="shadow", seed=SEED,
                            trained_gesture_sources=["missing"], version="context-v3-d1" if features else "d1-control")
            calibration[name] = details
            models[name] = Model(artifact)
            safe_json(out / ("model.json" if features else "control.json"), artifact)
        evaluated = {split: {name: compare(model, rows) for name, model in models.items()}
                     for split, rows in (("validation", selection), ("test", test), ("unseen_apps", novel))}
        common = {split: compare_shared(models, rows) for split, rows in (("test", test), ("unseen_apps", novel))}
        perf = {name: benchmark(model, test) for name, model in models.items()}
    report = {"backbone": MODEL_ID, "revision": REVISION, "input_sha256": signature["data"],
              "head_training_examples": len(fit), "public_examples": len(public), "classes": classes,
              "backbone_frozen": True, "backbone_measurements": backbone, "evaluation": evaluated,
              "shared_class_evaluation": common, "performance": perf, "calibration": calibration,
              "real_band_training_examples": 0, "deployment": "shadow"}
    safe_json(out / "report.json", report)
    return report
