"""Portable numeric artifacts. No pickle, dynamic imports, or executable model files."""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from .decision_features import DecisionFeatures, FEATURE_COUNT

from .encoder import ACTIONS, CONTEXT_WIDTH, HISTORY_WIDTH, SCHEMA_VERSION, SIGNAL_WIDTH, WIDTH, encode
from .schema import Action, CATEGORIES, ROLES


def softmax(logits):
    centered = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(centered)
    return weights / np.sum(weights, axis=-1, keepdims=True)


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def temporal_projection():
    # Exponentially weighted past events and a dedicated latest-event channel.
    classes = len(ACTIONS)
    out = np.zeros((WIDTH, CONTEXT_WIDTH + SIGNAL_WIDTH + classes * 2 + 2), dtype=np.float32)
    base = CONTEXT_WIDTH + SIGNAL_WIDTH
    out[:base, :base] = np.eye(base, dtype=np.float32)
    for i, weight in enumerate((.05, .09, .16, .26, .44)):
        out[base + i * classes:base + (i + 1) * classes, base:base + classes] = np.eye(classes) * weight
    out[base + 4 * classes:base + 5 * classes, base + classes:base + 2 * classes] = np.eye(classes)
    out[-2:, -2:] = np.eye(2)
    return out


def gated_projection(x):
    # Per-sample availability gate. Missing signal contributes zero; a real
    # calibrated confidence can modulate the signal branch when available.
    x = x.copy()
    start = CONTEXT_WIDTH
    available = 1 - x[:, start:start + 1]
    has_confidence = x[:, start + 9:start + 10]
    confidence = x[:, start + 8:start + 9]
    x[:, start:start + SIGNAL_WIDTH] *= available * (1 - has_confidence + has_confidence * confidence)
    return x


def fusion_inputs(x):
    base = CONTEXT_WIDTH + SIGNAL_WIDTH
    transformed = gated_projection(x)
    return transformed[:, :base], x[:, base:], np.column_stack((transformed[:, :base], x[:, -2:]))


def fusion_forward(x, weights):
    c, t, gate_input = fusion_inputs(x)
    cw, cb, co, cob, tw, tb, to, tob, gw, gb = weights
    ch, th = np.maximum(0, c @ cw + cb), np.maximum(0, t @ tw + tb)
    context, history = ch @ co + cob, th @ to + tob
    gate = sigmoid(gate_input @ gw + gb)
    return gate * context + (1 - gate) * history, (c, t, gate_input, ch, th, context, history, gate)


def baseline(context, gesture):
    history = context.interaction_history
    if "scroll" in context.available_actions and gesture.kind == "rotation":
        return Action.SCROLL
    if context.menu or context.dialog:
        return Action.CANCEL
    if history:
        return Action(history[-1])
    return Action.NONE


@dataclass(frozen=True)
class Prediction:
    action: Action
    confidence: float
    margin: float
    accepted: bool | None = None


class Model:
    def __init__(self, artifact):
        if artifact.get("schema") != SCHEMA_VERSION:
            raise ValueError("Incompatible model schema")
        self.family = artifact["family"]
        self.expects_band_signal = "real_band" in artifact.get("trained_gesture_sources", ())
        self.classes = tuple(Action(value) for value in artifact["classes"])
        if not 2 <= len(self.classes) <= len(ACTIONS) or len(set(self.classes)) != len(self.classes):
            raise ValueError("Invalid model classes")
        self.temperature = float(artifact["temperature"])
        self.threshold = float(artifact["threshold"])
        if not .1 <= self.temperature <= 10 or not 0 <= self.threshold <= 1.01:
            raise ValueError("Invalid calibration")
        self.projection = None
        self.affordance = None
        self.decision_features = None
        if "decision_features" in artifact:
            if self.family != "gbdt":
                raise ValueError("Decision features require a tree model")
            self.decision_features = DecisionFeatures(artifact["decision_features"])
        self.temporal_stats = artifact.get("temporal_stats", False)
        if self.temporal_stats is not False and (self.temporal_stats is not True or self.family != "gbdt"):
            raise ValueError("Invalid temporal feature transform")
        self.action_thresholds = None
        if "action_thresholds" in artifact:
            self.action_thresholds = np.asarray(artifact["action_thresholds"], dtype=np.float64)
            if (self.action_thresholds.shape != (4, len(self.classes))
                    or not np.isfinite(self.action_thresholds).all()
                    or np.any((self.action_thresholds < 0) | (self.action_thresholds > 1.01))):
                raise ValueError("Invalid contextual action thresholds")
        if "hover_affordance" in artifact:
            self.affordance = np.asarray(artifact["hover_affordance"], dtype=np.float32)
            if (self.family != "gbdt" or self.affordance.shape != (len(ROLES),)
                    or not np.isfinite(self.affordance).all() or np.any((self.affordance < 0) | (self.affordance > 1))):
                raise ValueError("Invalid auxiliary affordance prior")
        if self.family == "temporal":
            self.projection = temporal_projection()
        if self.family == "gated" and "fusion" in artifact:
            self.fusion = tuple(np.asarray(w, dtype=np.float32) for w in artifact["fusion"])
            width = self.fusion[0].shape[1]
            base, count = CONTEXT_WIDTH + SIGNAL_WIDTH, len(self.classes)
            shapes = ((base, width), (width,), (width, count), (count,),
                      (HISTORY_WIDTH, width), (width,), (width, count), (count,), (base + 2, 1), (1,))
            if (not 1 <= width <= 128 or tuple(w.shape for w in self.fusion) != shapes
                    or not all(np.isfinite(w).all() for w in self.fusion)):
                raise ValueError("Invalid fusion weights")
        elif self.family in {"mlp", "gated", "temporal"}:
            self.layers = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32))
                           for w, b in artifact["layers"]]
            width = self.projection.shape[1] if self.projection is not None else WIDTH
            if not 1 <= len(self.layers) <= 5:
                raise ValueError("Invalid network depth")
            for w, b in self.layers:
                if (b.ndim != 1 or not 1 <= len(b) <= 256 or w.shape != (width, len(b))
                        or not np.isfinite(w).all() or not np.isfinite(b).all()):
                    raise ValueError("Invalid network weights")
                width = len(b)
            if width not in (len(self.classes), 1 if len(self.classes) == 2 else -1):
                raise ValueError("Invalid output width")
        elif self.family == "gbdt":
            self.bias = np.asarray(artifact["bias"], dtype=np.float64)
            self.trees = artifact["trees"]
            if (self.bias.shape not in {(len(self.classes),), (1,) if len(self.classes) == 2 else (0,)}
                    or not np.isfinite(self.bias).all() or not 1 <= len(self.trees) <= 220):
                raise ValueError("Invalid tree model")
            for iteration in self.trees:
                if len(iteration) != len(self.bias):
                    raise ValueError("Invalid tree iteration")
                for tree in iteration:
                    if not 1 <= len(tree) <= 255:
                        raise ValueError("Invalid tree size")
                    for i, (feature, threshold, left, right, missing, leaf) in enumerate(tree):
                        if feature == -1:
                            if not math.isfinite(leaf):
                                raise ValueError("Invalid tree leaf")
                        elif not (0 <= feature < WIDTH + int(self.affordance is not None)
                                  + (len(ACTIONS) * 2 + 3 if self.temporal_stats else 0)
                                  + (FEATURE_COUNT if self.decision_features is not None else 0)
                                  and i < left < len(tree) and i < right < len(tree)
                                  and math.isfinite(threshold) and isinstance(missing, bool)):
                            raise ValueError("Invalid tree branch")
        else:
            raise ValueError("Unsupported model")

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.stat().st_size > 32_000_000:
            raise ValueError("Model exceeds the supported size")
        try:
            return cls(json.loads(path.read_text(encoding="utf-8")))
        except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as error:
            raise ValueError("Invalid model structure") from error

    def logits(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
            raise ValueError("Incompatible context vector")
        if self.affordance is not None:
            x = affordance_features(x, self.affordance)
        if self.temporal_stats:
            x = temporal_features(x)
        if self.decision_features is not None:
            x = self.decision_features.append(x)
        if self.family == "gbdt":
            values = np.tile(self.bias, (len(x), 1))
            for iteration in self.trees:
                for k, tree in enumerate(iteration):
                    if len(x) == 1:
                        i = 0
                        while tree[i][0] != -1:
                            feature, threshold, left, right, _, _ = tree[i]
                            i = left if x[0, feature] <= threshold else right
                        values[0, k] += tree[i][-1]
                    else:
                        active = [(0, np.arange(len(x)))]
                        while active:
                            node, rows = active.pop()
                            feature, threshold, left, right, _, leaf = tree[node]
                            if feature == -1:
                                values[rows, k] += leaf
                            else:
                                low = x[rows, feature] <= threshold
                                if np.any(low):
                                    active.append((left, rows[low]))
                                if not np.all(low):
                                    active.append((right, rows[~low]))
        elif self.family == "gated" and hasattr(self, "fusion"):
            values, _ = fusion_forward(x, self.fusion)
        else:
            if self.family == "gated":
                x = gated_projection(x)
            elif self.projection is not None:
                x = x @ self.projection
            values = x
            for w, b in self.layers[:-1]:
                values = np.maximum(0, values @ w + b)
            w, b = self.layers[-1]
            values = values @ w + b
        if values.shape[1] == 1:
            values = np.column_stack((np.zeros(len(values)), values[:, 0]))
        return values

    def probabilities(self, x):
        return softmax(self.logits(x) / self.temperature)

    def predict(self, context, gesture):
        x = np.asarray([encode(context, gesture)], dtype=np.float32)
        probabilities = self.probabilities(x)[0]
        best, second = np.argsort(probabilities)[-2:][::-1]
        return Prediction(self.classes[best], float(probabilities[best]),
                          float(probabilities[best] - probabilities[second]),
                          bool(self.acceptance(x, probabilities[None, :])[0]))

    def acceptance(self, x, probabilities):
        labels = probabilities.argmax(axis=1)
        confidence = probabilities[np.arange(len(labels)), labels]
        if self.action_thresholds is None:
            return confidence >= self.threshold
        group = observability(x)
        return confidence >= self.action_thresholds[group, labels]


def affordance_features(x, prior):
    start = len(CATEGORIES) + len(ROLES)
    return np.column_stack((x, x[:, start:start + len(ROLES)] @ prior))


def temporal_features(x):
    base = CONTEXT_WIDTH + SIGNAL_WIDTH
    sequence = x[:, base:WIDTH - 2].reshape(-1, 5, len(ACTIONS))
    present = sequence.sum(axis=2)
    count = present.sum(axis=1)
    frequency = sequence.sum(axis=1) / np.maximum(count[:, None], 1)
    recent = np.einsum("ntc,t->nc", sequence, np.asarray([.04, .08, .14, .26, .48], dtype=np.float32))
    matches = np.sum(sequence[:, :-1] * sequence[:, 1:], axis=(1, 2))
    diversity = (frequency > 0).sum(axis=1)
    return np.column_stack((x, frequency, recent, count / 5, matches / 4, diversity / 5)).astype(np.float32)


def observability(x):
    hover = len(CATEGORIES) + len(ROLES)
    has_hover = x[:, hover] < .5
    base = CONTEXT_WIDTH + SIGNAL_WIDTH
    has_history = x[:, base:WIDTH - 2].sum(axis=1) > 0
    # 0: both, 1: history only, 2: hover only, 3: neither.
    return (~has_hover).astype(int) + 2 * (~has_history).astype(int)
