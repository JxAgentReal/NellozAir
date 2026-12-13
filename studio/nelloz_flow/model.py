"""A shared temporal encoder with a word head and an open-vocabulary CTC head."""

from dataclasses import dataclass
import json
import math
import os
from tempfile import NamedTemporaryFile

import numpy as np

from .lexicon import short_code
from .prompts import ALPHABET, Language, SHORTHAND
from .signal import FEATURES, features


FORMAT = "nelloz-flow-sequence-v1"
CHARS = " " + ALPHABET
CHAR_IDS = {letter: i for i, letter in enumerate(CHARS)}
SHIFTS = (-6, -3, 0, 3, 6)
HIDDEN = 48
POOLS = 4
MIN_EXAMPLES = 12


def log_softmax(values):
    centered = values - np.max(values, axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def _ctc_paths(logp, target):
    symbols = np.zeros(2 * len(target) + 1, dtype=int)
    symbols[1::2] = target
    skip = np.zeros(symbols.size, dtype=bool)
    skip[2:] = (symbols[2:] != symbols[:-2]) & (symbols[2:] != 0)
    emissions = logp[:, symbols]
    alpha = np.full(emissions.shape, -np.inf)
    alpha[0, :2] = emissions[0, :2]
    for t in range(1, len(emissions)):
        prev = alpha[t - 1]
        current = alpha[t]
        current[:] = prev
        current[1:] = np.logaddexp(current[1:], prev[:-1])
        current[2:] = np.logaddexp(current[2:], np.where(skip[2:], prev[:-2], -np.inf))
        current += emissions[t]
    return symbols, skip, emissions, alpha, np.logaddexp(*alpha[-1, -2:])


def ctc_loss(logp, target):
    symbols, skip, emissions, alpha, total = _ctc_paths(logp, target)
    if not np.isfinite(total):
        return math.inf, np.zeros_like(logp)
    beta = np.full(alpha.shape, -np.inf)
    beta[-1, -2:] = 0
    for t in range(len(emissions) - 2, -1, -1):
        after = beta[t + 1] + emissions[t + 1]
        current = beta[t]
        current[:] = after
        current[:-1] = np.logaddexp(current[:-1], after[1:])
        current[:-2] = np.logaddexp(current[:-2], np.where(skip[2:], after[2:], -np.inf))
    paths = np.exp(alpha + beta - total)
    y = np.zeros_like(logp)
    for i, symbol in enumerate(symbols):
        y[:, symbol] += paths[:, i]
    return float(-total / len(target)), (np.exp(logp) - y) / len(target)


def ctc_candidates(logp, width=8):
    """Keep distinct blank/nonblank paths so repeated letters survive decoding."""
    beam = {"": (0., -math.inf)}
    for frame in logp:
        possible = np.argsort(frame)[-6:][::-1]
        expanded = {}
        def add(text, blank=-math.inf, letter=-math.inf):
            old = expanded.get(text, (-math.inf, -math.inf))
            expanded[text] = (float(np.logaddexp(old[0], blank)), float(np.logaddexp(old[1], letter)))
        for prefix, (blank, letter) in beam.items():
            total = float(np.logaddexp(blank, letter))
            add(prefix, blank=total + frame[0])
            for index in possible:
                if index == 0:
                    continue
                char = CHARS[index]
                if prefix.endswith(char):
                    add(prefix, letter=letter + frame[index])
                    candidate = blank
                else:
                    candidate = total
                if len(prefix) < 24:
                    add(prefix + char, letter=candidate + frame[index])
        beam = dict(sorted(expanded.items(), key=lambda item: np.logaddexp(*item[1]), reverse=True)[:width])
    return [word for word in beam if word]


def _inputs(frames, mean, scale):
    frames = np.clip((frames - mean) / scale, -5, 5)
    idx = np.arange(len(frames))
    return np.concatenate([frames[np.clip(idx + offset, 0, len(frames) - 1)] for offset in SHIFTS], axis=1)


def _groups(size):
    return np.minimum(POOLS - 1, np.arange(size) * POOLS // size)


@dataclass
class Example:
    word: str
    spelling: str
    mode: str
    session: str
    frames: np.ndarray

    @classmethod
    def from_samples(cls, meta, samples):
        return cls(meta["word"], meta["spelling"], meta["mode"], meta["session"], features(samples))


class FlowModel:
    def __init__(self, vocabulary, normalization, weights, info=None):
        self.vocabulary = tuple(vocabulary)
        self.mean, self.scale = normalization
        self.weights = weights
        self.info = info or {}

    def forward(self, frames):
        x = _inputs(frames, self.mean, self.scale)
        p = self.weights
        h = np.tanh(x @ p["input"] + p["bias"])
        groups = _groups(len(h))
        pooled = np.concatenate([h[groups == g].mean(axis=0) for g in range(POOLS)])
        return x, h, groups, pooled, log_softmax(h @ p["letters"] + p["letter_bias"]), \
            log_softmax(pooled @ p["word"] + p["word_bias"])

    def decode(self, frames, context="", language=None):
        language = language or Language()
        _, _, _, _, char_log, word_log = self.forward(frames)
        direct = dict(zip(self.vocabulary, word_log))
        context_pair = language.context(context)
        open_words = set(ctc_candidates(char_log))
        inverse = {value: word for word, value in SHORTHAND.items()}
        lexical = sorted(language.lexicon, key=lambda w: (-language.weight(w, context_pair), w))[:7]
        dictionary = set()
        for token in open_words:
            dictionary.update(language.dictionary(token))
        options = set(direct) | set(lexical) | dictionary | {inverse.get(w, w) for w in open_words}
        ranked = []
        for word in options:
            if not 1 <= len(word) <= 24 or any(ch not in CHAR_IDS for ch in word):
                continue
            variants = {word}
            abbreviation = short_code(word)
            if abbreviation in open_words:
                variants.add(abbreviation)
            if word in SHORTHAND:
                variants.add(SHORTHAND[word])
            score = -math.inf
            for variant in variants:
                target = [CHAR_IDS[ch] for ch in variant]
                if len(char_log) <= len(target) + sum(a == b for a, b in zip(target, target[1:])):
                    continue
                likelihood = _ctc_paths(char_log, target)[-1]
                score = max(score, float(likelihood) / (len(target) ** .60))
            if not np.isfinite(score):
                continue
            # Context breaks close ties. Both the word and letter heads derive from EMG.
            lexical_signal = direct.get(word, math.log(.032))
            language_bonus = min(.40, .12 * math.log1p(language.weight(word, context_pair)))
            ranked.append((float(score + 1.5 * lexical_signal + language_bonus), word))
        ranked.sort(reverse=True)
        if not ranked:
            return []
        best = ranked[0][0]
        denominator = sum(math.exp(score - best) for score, _ in ranked)
        return [{"word": word, "confidence": round(math.exp(score - best) / denominator, 3),
                 "seen": word in direct} for score, word in ranked[:5]]

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
            pending = file.name
        try:
            np.savez_compressed(pending, vocabulary=np.asarray(self.vocabulary),
                                metadata=json.dumps({"format": FORMAT, **self.info}, ensure_ascii=False),
                                mean=self.mean, scale=self.scale, **self.weights)
            os.replace(pending, path)
        finally:
            if os.path.exists(pending):
                os.unlink(pending)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["metadata"]))
            if info.pop("format") != FORMAT:
                raise ValueError("Unbekanntes Neural-Flow-Modellformat.")
            keys = ("input", "bias", "letters", "letter_bias", "word", "word_bias")
            return cls(tuple(data["vocabulary"]), (data["mean"], data["scale"]),
                       {key: data[key] for key in keys}, info)


def _weight(rng, n, k):
    return rng.normal(0, 1 / math.sqrt(n), (n, k)).astype(np.float32)


def _loss_gradient(model, example, word_id):
    x, h, groups, pooled, chars, words = model.forward(example.frames)
    p = model.weights
    spelling = [CHAR_IDS[char] for char in example.spelling]
    ctc, letters_delta = ctc_loss(chars, spelling)
    if not math.isfinite(ctc):
        ctc = 0
    letters_delta = (.65 * letters_delta).astype(np.float32)
    words_delta = np.exp(words)
    words_delta[word_id] -= 1
    hidden = letters_delta @ p["letters"].T
    pool_delta = (p["word"] @ words_delta).reshape(POOLS, HIDDEN)
    hidden += pool_delta[groups] / np.bincount(groups, minlength=POOLS)[groups, None]
    hidden *= 1 - h * h
    return float(.65 * ctc - words[word_id]), {
        "input": x.T @ hidden, "bias": hidden.sum(axis=0), "letters": h.T @ letters_delta,
        "letter_bias": letters_delta.sum(axis=0), "word": np.outer(pooled, words_delta), "word_bias": words_delta
    }


def train(examples, progress=lambda **_: None, epochs=None):
    if len(examples) < MIN_EXAMPLES:
        raise ValueError(f"Mindestens {MIN_EXAMPLES} aufgezeichnete Wörter für das erste Modell.")
    vocabulary = sorted({example.word for example in examples})
    if len(vocabulary) < 3:
        raise ValueError("Für das erste Modell fehlen drei verschiedene Wörter.")
    rng = np.random.default_rng(42)
    norm_values = np.concatenate([example.frames[::max(1, len(example.frames) // 42)] for example in examples])
    mean = norm_values.mean(axis=0)
    scale = np.maximum(.09, norm_values.std(axis=0))
    p = {"input": _weight(rng, FEATURES * len(SHIFTS), HIDDEN), "bias": np.zeros(HIDDEN, np.float32),
         "letters": _weight(rng, HIDDEN, len(CHARS)), "letter_bias": np.zeros(len(CHARS), np.float32),
         "word": _weight(rng, HIDDEN * POOLS, len(vocabulary)), "word_bias": np.zeros(len(vocabulary), np.float32)}
    p["letter_bias"][0] = 1.7
    model = FlowModel(vocabulary, (mean, scale), p)
    ids = {word: i for i, word in enumerate(vocabulary)}
    adam_m = {key: np.zeros_like(value) for key, value in p.items()}
    adam_v = {key: np.zeros_like(value) for key, value in p.items()}
    epochs = epochs or (18 if len(examples) < 70 else 12 if len(examples) < 320 else 8)
    step = 0
    batch_size = min(8, max(3, len(examples) // 10))
    for epoch in range(epochs):
        losses = []
        order = rng.permutation(len(examples))
        for begin in range(0, len(order), batch_size):
            step += 1
            batch = order[begin:begin + batch_size]
            merged = {key: np.zeros_like(value) for key, value in p.items()}
            for index in batch:
                ex = examples[index]
                loss, gradient = _loss_gradient(model, ex, ids[ex.word])
                losses.append(loss)
                for key in merged:
                    merged[key] += gradient[key]
            lr = .0045 * (1 - .55 * epoch / epochs)
            for key, value in p.items():
                grad = np.clip(merged[key] / len(batch), -3, 3)
                adam_m[key] = .9 * adam_m[key] + .1 * grad
                adam_v[key] = .999 * adam_v[key] + .001 * grad * grad
                value -= lr * (adam_m[key] / (1 - .9 ** step)) / (np.sqrt(adam_v[key] / (1 - .999 ** step)) + 1e-7)
        progress(epoch=epoch + 1, epochs=epochs, loss=round(float(np.mean(losses)), 3))
    model.info = {"examples": len(examples), "vocabulary": len(vocabulary), "architecture": "temporal-ctc-word"}
    return model


def evaluate(model, examples, language):
    buckets = {"seen": {"n": 0, "top1": 0, "top3": 0}, "novel": {"n": 0, "top1": 0, "top3": 0}}
    air = {"n": 0, "top1": 0}
    for ex in examples:
        match = [row["word"] for row in model.decode(ex.frames, language=language)]
        group = buckets["seen" if ex.word in model.vocabulary else "novel"]
        group["n"] += 1
        group["top1"] += int(bool(match) and ex.word == match[0])
        group["top3"] += int(ex.word in match[:3])
        if ex.mode.startswith("air"):
            air["n"] += 1
            air["top1"] += int(bool(match) and ex.word == match[0])
    return {**buckets, "air": air}
