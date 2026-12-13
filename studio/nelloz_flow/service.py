"""Pairing, labelled acquisition, model lifecycle and live word detection."""

from collections import deque
import hmac
import json
import re
import secrets
import subprocess
import sys
from threading import Lock, Thread
from time import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np

from studio_semg import BandCapture
from . import model, prompts, signal
from .morse import MorseInput
from .pocket import PocketLab
from .store import Store


IDENTIFIER = re.compile("[a-f0-9]{32}")
LOCAL_OWNER = "desktop"
PHONE_MODES = prompts.PHONE_MODES
AIR_MODES = ("air", "air-short")
KEYS = prompts.key_positions()


def ident(value):
    if not isinstance(value, str) or not IDENTIFIER.fullmatch(value):
        raise ValueError("Ungültige Aufnahmekennung.")
    return value


def number(value, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError("Ungültige Zeit- oder Positionsangabe.")
    return float(value)


class Pairing:
    def __init__(self, store):
        self.store = store
        self.lock = Lock()
        self.token = ""
        self.expires = 0

    def invitation(self, rotate=False):
        with self.lock:
            if rotate or time() > self.expires:
                self.token = secrets.token_urlsafe(24)
                self.expires = time() + 600
            return self.token, self.expires

    def claim(self, proof):
        with self.lock:
            if type(proof) is not str or len(proof) != 32 or time() > self.expires or not hmac.compare_digest(self.token, proof):
                raise ValueError("Handy-Link abgelaufen. Zeige am PC einen neuen QR-Code an.")
            token = secrets.token_urlsafe(32)
            self.store.register_phone(token)
            self.expires = 0
            return token

    def revoke(self):
        with self.lock:
            self.store.disconnect_phones()
            self.expires = 0


class SharedBand:
    """Share the existing studio's physical recorder and consume its raw frame spool."""
    def __init__(self, directory, studio_origin, studio_root):
        self.reader = BandCapture(directory)
        self.origin = studio_origin
        self.studio_root = studio_root
        self.lock = Lock()
        self.process = None

    def _call(self, path, post=False, timeout=1.5):
        request = Request(self.origin + path, b"{}" if post else None,
                          {"Origin": self.origin, "Content-Type": "application/json"} if post else {})
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def snapshot(self):
        return self.reader.snapshot()

    def status(self):
        live = self.reader.status()["live"]
        if live:
            return {"live": True, "stage": "recording"}
        try:
            status = self._call("/api/semg-status")
        except (URLError, OSError, ValueError):
            return {"live": False, "stage": "studio-starting" if self.process and self.process.poll() is None else "idle"}
        return {"live": bool(status.get("live")), "stage": status.get("recorder_stage", "idle")}

    def start(self):
        with self.lock:
            if self.reader.status()["live"]:
                return {"live": True, "stage": "recording"}
            try:
                status = self._call("/api/semg-status")
            except (URLError, OSError, ValueError):
                if self.process is None or self.process.poll() is not None:
                    self.process = subprocess.Popen(
                        [sys.executable, "-B", "studio.py", "--no-browser", "--local-config", "studio.local.json"],
                        cwd=self.studio_root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                return {"live": False, "stage": "studio-starting"}
            if not status.get("recorder") and not status.get("live"):
                status = self._call("/api/band-start", post=True, timeout=4)
            return {"live": bool(status.get("live")), "stage": status.get("recorder_stage", "adapter")}


def path_distance(trace, expected):
    xy = np.asarray([point[:2] for point in trace], dtype=float)
    if len(xy) < 3:
        raise ValueError("Die Wischspur ist zu kurz.")
    expected_xy = np.asarray([KEYS[ch] for ch in expected], dtype=float)
    distances = np.linalg.norm((expected_xy[:, None] - xy[None, :]) * [11., 3.], axis=-1)
    # Best ordered series of closest keys; a repeated letter can share its point.
    ordered = np.full(len(xy), np.inf)
    ordered[:max(1, len(xy) // 5)] = distances[0, :max(1, len(xy) // 5)]
    for i, row in enumerate(distances[1:], 1):
        prefix = np.minimum.accumulate(ordered)
        if expected[i] != expected[i - 1]:
            prefix = np.r_[np.inf, prefix[:-1]]
        ordered = prefix + row
    boundary = min(3, len(xy) - 1)
    return float(np.min(ordered[-max(2, len(xy) // 4):]) / len(expected)), \
        min(distances[0, :boundary + 1]), min(distances[-1, -boundary - 1:])


def checked_trace(value, end_ms, start_ms):
    if not isinstance(value, list) or not 1 <= len(value) <= 360:
        raise ValueError("Die beobachtete Eingabe fehlt. Versuche das Wort erneut.")
    points = []
    elapsed = -1
    for point in value:
        if not isinstance(point, list) or len(point) not in (3, 4):
            raise ValueError("Ungültiger Punkt in der Wischspur.")
        x, y = [number(value, 0, 1) for value in point[:2]]
        stamp = number(point[2], 0, end_ms - start_ms + 25)
        if stamp < elapsed:
            raise ValueError("Die Wischspur wurde unterbrochen.")
        elapsed = stamp
        key = point[3] if len(point) == 4 else None
        if key is not None and (not isinstance(key, str) or key not in KEYS):
            raise ValueError("Unbekannte Taste.")
        points.append([x, y, stamp, key])
    return points


class PersonalModel:
    def __init__(self, store, path):
        self.store, self.path = store, path
        self.lock = Lock()
        self.phase = {"running": False}
        self.loaded = model.FlowModel.load(path) if path.is_file() else None

    def current(self):
        with self.lock:
            return self.loaded

    def health(self):
        with self.lock:
            return {**self.phase, "model": dict(self.loaded.info) if self.loaded else None}

    def start(self, action="train", force=False):
        if action not in ("train", "evaluate"):
            raise ValueError("Unbekannter Modellauftrag.")
        counts = self.store.summary(anchor_only=True)
        with self.lock:
            if self.phase.get("running"):
                return
            loaded = self.loaded
            if action == "evaluate":
                if not loaded or not counts["test"]:
                    if force:
                        raise ValueError("Für die Auswertung brauchst du ein Modell und eine Prüfrunde.")
                    return
                if not force and counts["test"] - loaded.info.get("test_examples", 0) < 5:
                    return
            else:
                enough = counts["train"] >= model.MIN_EXAMPLES and len(counts["labels"]) >= 3
                if not enough:
                    if force:
                        raise ValueError("Erfasse mindestens zwölf Wörter mit mindestens drei unterschiedlichen Wörtern.")
                    return
                if loaded and not force and counts["train"] - loaded.info.get("examples", 0) < 15:
                    return
            self.phase = {"running": True, "action": action}
        Thread(target=self._run, args=(action, loaded), daemon=True).start()

    def _progress(self, **fields):
        with self.lock:
            self.phase.update(fields)

    def _run(self, action, previous):
        try:
            if action == "train":
                training = [model.Example.from_samples(row, raw) for row, raw in self.store.read_takes("train", anchor_only=True)]
                fitted = model.train(training, self._progress)
                fitted.info["trained_ms"] = signal.unix_ms()
                fitted.info["training_sessions"] = len({item.session for item in training})
            else:
                fitted = model.FlowModel(previous.vocabulary, (previous.mean, previous.scale),
                                         previous.weights, info=dict(previous.info))
            samples = [model.Example.from_samples(row, raw) for row, raw in self.store.read_takes("test", anchor_only=True)]
            if samples:
                self._progress(evaluating=True)
                fitted.info["metrics"] = model.evaluate(fitted, samples, prompts.Language())
                fitted.info["test_examples"] = len(samples)
            fitted.save(self.path)
            with self.lock:
                self.loaded = fitted
                self.phase = {"running": False, "success": action}
        except (ValueError, OSError, ArithmeticError) as error:
            with self.lock:
                self.phase = {"running": False, "error": str(error)}


class Listen:
    """Detect completed continuous movements with a quiet-calibrated hysteresis gate."""
    def __init__(self, band, decoder, language):
        self.lock = Lock()
        self.band, self.decoder, self.language = band, decoder, language
        self.reset()

    def reset(self):
        self.id = None
        self.tail = None
        self.calibration = None
        self.activation = self.release = None
        self.pending = []
        self.lead = deque(maxlen=7)
        self.segment = []
        self.high = self.low = 0

    def arm(self):
        if self.decoder.current() is None:
            raise ValueError("Trainiere zuerst ein persönliches Flow-Modell.")
        now = signal.unix_ms()
        quiet = signal.read_span(self.band, now - 1100, now - 160)
        with self.lock:
            self.reset()
            self.calibration = signal.noise_profile(quiet.samples)
            quiet_scores = signal.motion_scores(quiet.samples, self.calibration)
            onset, end = np.percentile(quiet_scores, [99, 97])
            self.release = max(.85, float(end) + .16)
            self.activation = max(1.35, float(onset) + .24, self.release + .24)
            self.tail = self.band.snapshot()[-1][:2]
            self.id = uuid4().hex
            return {"id": self.id}

    def motion(self, samples):
        score = float(signal.motion_scores(samples, self.calibration)[0])
        if not self.segment:
            self.lead.append(samples)
            self.high = self.high + 1 if score >= self.activation else 0
            if self.high >= 3:
                self.segment = list(self.lead)
            return None
        self.segment.append(samples)
        self.low = self.low + 1 if score < self.release else max(0, self.low - 4)
        if self.low < 19 and len(self.segment) < 360:
            return None
        words = self.segment[:len(self.segment) - max(0, self.low - 5)]
        self.segment = []
        self.lead.clear()
        self.high = self.low = 0
        if not 12 <= len(words) < 350:
            return None
        return np.concatenate(words)

    def poll(self, session, context):
        with self.lock:
            if not self.id or session != self.id:
                raise ValueError("Die Live-Kalibrierung ist abgelaufen. Starte erneut.")
            frames = self.band.snapshot()
            if not frames or signal.unix_ms() - frames[-1][2] > 1700:
                self.reset()
                raise ValueError("Der Banddatenstrom wurde unterbrochen. Starte nach der Verbindung erneut.")
            found = next((i for i in range(len(frames) - 1, -1, -1) if frames[i][:2] == self.tail), -1)
            if found < 0:
                self.reset()
                raise ValueError("Der Banddatenstrom ist neu gestartet. Kalibriere noch einmal.")
            decoded = []
            for frame in frames[found + 1:]:
                if frame[0] != self.tail[0] + 1:
                    self.pending.clear()
                    self.segment.clear()
                    self.lead.clear()
                    self.high = self.low = 0
                self.tail = frame[:2]
                self.pending.extend(frame[3])
                if len(self.pending) < signal.HOP:
                    continue
                finished = self.motion(np.asarray(self.pending, dtype=np.uint16))
                self.pending.clear()
                if finished is None:
                    continue
                try:
                    signal.verify_signal(finished)
                    prediction = self.decoder.current().decode(signal.features(finished), context, self.language())
                except signal.SignalError:
                    continue
                if prediction:
                    decoded.append({"id": uuid4().hex, "options": prediction})
            return {"waiting": not bool(self.segment), "predictions": decoded}

    def stop(self, session):
        with self.lock:
            if session == self.id:
                self.reset()


class Flow:
    def __init__(self, directory, band, pocket_dir=None):
        self.band = band
        self.store = Store(directory / "recordings.sqlite3")
        self.pairing = Pairing(self.store)
        self.model = PersonalModel(self.store, directory / "flow-model-h.npz")
        self.language_lock = Lock()
        self.language_state = prompts.Language(self.store.written_sentences())
        self.listen = Listen(band, self.model, self.language)
        self.morse = MorseInput(band, directory / "morse-model.json")
        self.pocket = PocketLab(pocket_dir or directory / "pocket", band, directory.parent / "beat")

    def language(self):
        with self.language_lock:
            return self.language_state

    def suggest(self, text):
        language = self.language()
        return {"words": language.suggestions(text), "continuation": language.continuation(text)}

    def remember(self, text):
        cleaned = " ".join(prompts.words(text))
        if len(cleaned) >= 4:
            self.store.remember(cleaned)
            with self.language_lock:
                self.language_state = prompts.Language(self.store.written_sentences())

    def record(self, payload, owner):
        session, take = ident(payload.get("session")), ident(payload.get("take"))
        already = self.store.already_saved(take, session, owner)
        if already:
            return {"target": already, "saved": True}
        target = self.store.state(session, owner)
        if payload.get("position") != target["position"]:
            raise ValueError("Die Aufgabe hat gewechselt. Lade das aktuelle Wort.")
        mode = target["mode"]
        anchor = target["anchor"]
        if not anchor:
            raise ValueError("Lade die Seite einmal neu, um mit dem neuen Startpunkt H zu beginnen.")
        now = signal.unix_ms()
        start = round(number(payload.get("start_ms"), now - 16000, now + 250))
        end = round(number(payload.get("end_ms"), start + signal.MIN_MS, min(now + 280, start + signal.MAX_MS)))
        clock_error = number(payload.get("clock_error", 0), 0, 90)
        if mode in PHONE_MODES:
            trace = checked_trace(payload.get("trace"), end, start)
            x, y = KEYS[anchor]
            first_x, first_y, _, first_key = trace[0]
            if first_key != anchor or abs(first_x - x) > .5 / 11 or abs(first_y - y) > 1 / 6:
                raise ValueError("Beginne jede Eingabe auf H.")
            spelling = anchor + target["spelling"]
            if mode == "type":
                keys = "".join(point[3] for point in trace if point[3])
                if keys != spelling:
                    raise ValueError("Tippe zuerst H und danach das angezeigte Kürzel.")
            else:
                error, first, last = path_distance(trace, spelling)
                if error > 1.15 or max(first, last) > 1.7:
                    raise ValueError("Wische von H durch die Buchstaben des Kürzels.")
            span = signal.read_span(self.band, start - signal.PRE_MS, end + signal.POST_MS)
        else:
            trace = []
            quiet = signal.read_span(self.band, start - 650, start - 190)
            span = signal.read_span(self.band, start - 120, end + signal.POST_MS)
            span = signal.trim_motion(span, signal.noise_profile(quiet.samples))
        signal.verify_signal(span.samples)
        updated, created = self.store.save_word(take, owner, target, span, trace, clock_error)
        if created:
            self.model.start("train" if target["role"] == "train" else "evaluate")
        return {"target": updated, "saved": True, "sample_count": len(span.samples)}
