"""International Morse and a prefix-free alphabet for two finger contacts."""

from collections import Counter, deque
from functools import lru_cache
import heapq
import json
from threading import Lock
from uuid import uuid4

import numpy as np

from studio_model import classify, fit_centers, similarities
from . import signal


SYMBOLS = (".", "-")
REPETITIONS = 6
CALIBRATION_ORDER = tuple("..--" * (REPETITIONS // 2))
CHECK_ORDER = tuple(".--.-.")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ÄÖÜ"
CODES = (
    ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - "
    "..- ...- .-- -..- -.-- --.. ----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----. "
    ".-.- ---. ..--"
).split()
MORSE = dict(zip(LETTERS, CODES, strict=True))
DECODE = {code: char for char, code in MORSE.items()}


def letters(word):
    return "".join(char for char in word.upper() if char in MORSE)


def prefix_codes(weights):
    heap = [(weight, i, word) for i, (word, weight) in enumerate(sorted(weights.items()))]
    heapq.heapify(heap)
    index = len(heap)
    while len(heap) > 1:
        left, _, a = heapq.heappop(heap)
        right, _, b = heapq.heappop(heap)
        heapq.heappush(heap, (left + right, index, (a, b)))
        index += 1
    result = {}

    def walk(node, code):
        if isinstance(node, str):
            result[node] = code
        else:
            walk(node[0], code + ".")
            walk(node[1], code + "-")

    walk(heap[0][2], "")
    return result


@lru_cache(maxsize=1)
def fast_alphabet():
    # Equal weighting of the German and English Tatoeba snapshots, per million.
    # Keep these weights fixed so that the learned codes survive corpus updates.
    counts = (
        146352, 58297, 14541, 25787, 33102, 119114, 12554, 20511, 50947, 70037,
        1536, 11027, 32340, 29610, 61351, 44055, 9735, 378, 52702, 61781,
        67504, 26219, 7184, 18580, 681, 13116, 5012,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1859, 1548, 2541,
    )
    return prefix_codes({char: max(1300, count) for char, count in zip(" " + LETTERS, counts, strict=True)})


def describe_task(target, scheme):
    word = target["word"]
    groups = practice_code(word, scheme)
    if scheme == "fast" and target["word_index"] + 1 < len(target["words"]):
        groups.append({"label": "Leerzeichen", "code": fast_alphabet()[" "]})
    return {**target, "exercise": word, "groups": groups}


def practice_code(word, scheme):
    if scheme == "fast":
        alphabet = fast_alphabet()
    else:
        alphabet = MORSE
    return [{"label": char, "code": alphabet[char]} for char in letters(word)]


class Message:
    """Decode prefix letters immediately or use pauses for international Morse."""

    def __init__(self, scheme):
        self.fast = scheme == "fast"
        self.alphabet = {code: char for char, code in fast_alphabet().items()} if self.fast else {}
        self.prefixes = {code[:n] for code in self.alphabet for n in range(1, len(code))}
        self.text = self.code = self.word = ""
        self.last = None

    def flush(self, now):
        if self.last is None:
            return
        gap = now - self.last
        if self.fast:
            if gap >= 1800:
                self.discard_partial()
            return
        if self.code and gap >= 700:
            self.word += DECODE.get(self.code, "?")
            self.code = ""
        if self.word and gap >= 1550:
            self.text = " ".join(filter(None, (self.text, self.word)))[-2000:]
            self.word = ""
            self.last = None

    def input(self, symbol, stamp):
        self.flush(stamp)
        self.code += symbol
        if not self.fast:
            self.last = stamp
            return
        if self.code in self.alphabet:
            char = self.alphabet[self.code]
            self.text = (self.text + char)[-2000:]
            self.discard_partial()
        elif self.code not in self.prefixes:
            self.discard_partial()
        else:
            self.last = stamp

    def discard_partial(self):
        self.code = ""
        if self.fast or not self.word:
            self.last = None

    def state(self):
        return {"text": self.text if self.fast else " ".join(filter(None, (self.text, self.word))),
                "pending": self.code, "spelling": not self.fast,
                "space_code": fast_alphabet()[" "] if self.fast else None}


def gesture_features(blocks):
    features = signal.features(np.concatenate(blocks))
    active = features[np.argsort(features[:, 8:16].mean(axis=1))[-max(3, len(features)//2):]]
    rms = np.median(active[:, :8], axis=0)
    variation = np.median(active[:, 8:16], axis=0)
    return np.concatenate((rms - rms.mean(), variation - variation.mean())).tolist()


def build_classifier(examples):
    fitted = fit_centers(examples, SYMBOLS)
    correct = Counter()
    for i, (label, vector) in enumerate(examples):
        held = fit_centers(examples[:i] + examples[i+1:], SYMBOLS)
        best, _, margin = similarities(held, vector)
        if best == label and margin > 0:
            correct[label] += 1
    if any(correct[label] < REPETITIONS - 2 for label in SYMBOLS):
        return None, dict(correct)
    limits = {}
    for label in SYMBOLS:
        distances = []
        for actual, vector in examples:
            if actual == label:
                normalized = (np.array(vector) - fitted["mean"]) / fitted["scale"]
                distances.append(np.sqrt(np.mean((normalized - fitted["centers"][label]) ** 2)))
        limits[label] = max(.7, float(max(distances)) * 1.65)
    return {**fitted, "limits": limits, "margin": .11, "checked": dict(correct)}, dict(correct)


class ContactGate:
    """One event per activation and release, independent of symbol duration."""

    def __init__(self, quiet, extract=gesture_features):
        self.profile = signal.noise_profile(quiet)
        self.extract = extract
        baseline = signal.motion_scores(quiet, self.profile)
        center = np.median(baseline)
        spread = np.median(np.abs(baseline - center))
        # A stray contact during the rest measurement must not set the threshold.
        baseline = baseline[baseline <= center + max(1., 6 * spread)]
        self.release = max(.85, float(np.percentile(baseline, 97)) + .15)
        self.start = max(1.3, self.release + .30, float(np.percentile(baseline, 99)) + .25)
        self.clear()

    def clear(self):
        self.lead = deque(maxlen=4)
        self.segment = []
        self.high = self.low = self.cooldown = 0
        self.wait_release = False

    def push(self, block):
        score = float(signal.motion_scores(block, self.profile)[0])
        if self.wait_release:
            self.low = self.low + 1 if score < self.release else 0
            if self.low >= 5:
                self.wait_release = False
                self.low = 0
                self.cooldown = 4
            return None
        if self.segment:
            self.segment.append(block)
            self.low = self.low + 1 if score < self.release else 0
            if self.low >= 5 or len(self.segment) >= 55:
                capture = self.segment
                self.wait_release = self.low < 5
                self.segment = []
                self.lead.clear()
                self.high = self.low = 0
                self.cooldown = 4
                return self.extract(capture)
            return None
        self.lead.append(block)
        if self.cooldown:
            self.cooldown -= 1
            return None
        self.high = self.high + 1 if score >= self.start else 0
        if self.high >= 2:
            self.segment = list(self.lead)
        return None


class MorseInput:
    def __init__(self, band, path):
        self.band, self.path = band, path
        self.lock = Lock()
        self.session = None
        self.model = None
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("format") == "nelloz-morse-v1":
                self.model = saved["model"]

    def ready(self):
        with self.lock:
            return self.model is not None

    def arm(self, owner, scheme, learn, free, verify=False):
        now = signal.unix_ms()
        quiet = signal.read_span(self.band, now - 1200, now - 150)
        with self.lock:
            if not learn and self.model is None:
                raise ValueError("Lerne Punkt und Strich zuerst ein.")
            frames = self.band.snapshot()
            if not frames:
                raise ValueError("Das Band liefert gerade keine Daten. Verbinde es erneut.")
            self.session, self.owner = uuid4().hex, owner
            self.gate = ContactGate(quiet.samples)
            self.message = Message(scheme) if free else None
            self.calibration = [] if learn else None
            self.verification = [] if verify else None
            self.latest = None
            self.check = None
            self.tail = frames[-1][:2]
            self.release_until = 0
            self.pending = []
            return {"id": self.session}

    def _checked(self, owner, ident):
        if self.session is None or self.session != ident or self.owner != owner:
            raise ValueError("Die Morse-Eingabe wurde beendet. Starte sie erneut.")

    def stop(self, owner, ident):
        with self.lock:
            if self.session == ident and self.owner == owner:
                self.session = None

    def _learn(self, vector, stamp):
        if stamp < self.release_until:
            return
        number = len(self.calibration)
        label = CALIBRATION_ORDER[number]
        self.calibration.append((label, vector))
        if len(self.calibration) != len(CALIBRATION_ORDER):
            if CALIBRATION_ORDER[number + 1] != label:
                self.release_until = stamp + 500
            return
        model, check = build_classifier(self.calibration)
        self.check = {"accepted": model is not None, "matches": check}
        if model is not None:
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"format": "nelloz-morse-v1", "model": model}, allow_nan=False),
                                 encoding="utf-8")
            temporary.replace(self.path)
            self.model = model

    def poll(self, owner, ident, missed=None):
        with self.lock:
            self._checked(owner, ident)
            frames = self.band.snapshot()
            if not frames or signal.unix_ms() - frames[-1][2] > 1700:
                self.session = None
                raise ValueError("Der Banddatenstrom wurde unterbrochen. Verbinde das Band und starte erneut.")
            found = next((i for i in range(len(frames)-1, -1, -1) if frames[i][:2] == self.tail), -1)
            if found == -1:
                self.session = None
                raise ValueError("Der Banddatenstrom ist neu gestartet. Starte die Morse-Eingabe erneut.")
            events = []
            interrupted = False
            for frame in frames[found+1:]:
                if frame[0] != self.tail[0] + 1:
                    self.pending.clear()
                    self.gate.clear()
                    interrupted = True
                    if self.message is not None:
                        self.message.discard_partial()
                self.tail = frame[:2]
                self.pending.extend(frame[3])
                if len(self.pending) < signal.HOP:
                    continue
                block = np.asarray(self.pending, dtype=np.uint16)
                self.pending.clear()
                vector = self.gate.push(block)
                if vector is None:
                    continue
                stamp = frame[1] / 1000
                if self.calibration is not None:
                    if self.check is None:
                        self._learn(vector, stamp)
                    continue
                label = classify(self.model, vector)["label"]
                self.latest = label
                if self.verification is not None:
                    if len(self.verification) < len(CHECK_ORDER) and stamp >= self.release_until:
                        self.verification.append({"expected": CHECK_ORDER[len(self.verification)], "detected": label})
                        self.release_until = stamp + 480
                    continue
                events.append(label)
                if self.message is not None:
                    if label in SYMBOLS:
                        self.message.input(label, stamp)
                    else:
                        self.message.discard_partial()
            count = len(self.calibration) if self.calibration is not None else None
            result = {"events": events, "count": count, "repetitions": REPETITIONS,
                      "check": self.check, "pressed": bool(self.gate.segment),
                      "latest": self.latest, "interrupted": interrupted}
            settled = frames[-1][1] / 1000 >= self.release_until
            if self.calibration is not None and count < len(CALIBRATION_ORDER):
                cue = CALIBRATION_ORDER[count]
                result.update(cue=cue, cue_count=sum(label == cue for label, _ in self.calibration),
                              settle=not settled)
            if self.verification is not None:
                n = len(self.verification)
                if missed == n and n < len(CHECK_ORDER) and settled and not self.gate.segment:
                    self.verification.append({"expected": CHECK_ORDER[n], "detected": "missed"})
                    self.release_until = frames[-1][1] / 1000 + 480
                    settled = False
                    n += 1
                result.update(verification=list(self.verification), verify_total=len(CHECK_ORDER),
                              verify_cue=CHECK_ORDER[n] if n < len(CHECK_ORDER) else None,
                              settle=not settled)
            if self.message is not None:
                self.message.flush(frames[-1][1] / 1000)
                result.update(self.message.state())
            return result
