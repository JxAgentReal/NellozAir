"""Beat-aligned capture and automatic training for short finger taps."""

from collections import Counter
import json
import math
import re
from statistics import median
from threading import Lock
from time import time

import studio_model as model
from studio_semg import PROFILE


TAP_PROFILE = {**PROFILE, "source": model.BAND_TAP_PROFILE}
BIN = 16
ROUND_COUNT = model.TAP_REPETITIONS
LEGACY_ROUND_COUNT = 12
BATCH_SIZE = 12
ROUND_ID = re.compile(r"[a-f0-9]{32}")


def activity(samples):
    """Mean absolute first difference by channel, in ~8 ms bins."""
    result = []
    for i in range(0, len(samples) - BIN, BIN):
        sums = [0] * len(TAP_PROFILE["channels"])
        for before, after in zip(samples[i:i + BIN], samples[i + 1:i + BIN + 1]):
            for ch, (a, b) in enumerate(zip(before, after)):
                sums[ch] += abs(b - a)
        result.append([value / BIN for value in sums])
    return result


def noise_reference(samples):
    levels = activity(samples)
    centers = [median(column) for column in zip(*levels)]
    scales = [max(5, center * .30, 2 * median(abs(value - center) for value in column))
              for center, column in zip(centers, zip(*levels))]
    return centers, scales


def tap_window(samples, reference, label):
    """Return a short segment and a quality message. The cue supplies the finger label."""
    clipped = sum(value in (0, 65535) for row in samples for value in row)
    if clipped > .08 * len(samples) * len(TAP_PROFILE["channels"]):
        return None, "Signal übersteuert"
    centers, scales = reference
    scores = []
    for level in activity(samples):
        strongest = sorted((value - center) / scale for value, center, scale in zip(level, centers, scales))[-3:]
        scores.append(sum(strongest) / len(strongest))
    # Smooth a single noisy bin without smoothing away the initial muscle activation.
    smooth = [(scores[i - 1] + 2 * scores[i] + scores[i + 1]) / 4
              for i in range(1, len(scores) - 1)]
    peak = max(range(len(smooth)), key=smooth.__getitem__)
    strength = smooth[peak]
    middle = (len(samples) - model.TAP_SAMPLES) // 2
    if label == "rest":
        return (None, "Bewegung in der Ruhe") if strength >= 4 else (middle, "Erfasst")
    if strength < 3.5 or sum(score >= 2.5 for score in smooth[max(0, peak - 2):peak + 3]) < 2:
        return None, "Kein deutlicher Tipp"
    for i in range(2, len(smooth) - 2):
        if (abs(i - peak) * BIN >= model.BAND_HZ * .125 and
                smooth[i] == max(smooth[i - 2:i + 3]) and smooth[i] >= max(4.5, strength * .76)
                and min(smooth[min(i, peak):max(i, peak) + 1]) < 2):
            return None, "Mehrere Signalspitzen"
    onset = peak
    while onset > max(0, peak - 9) and smooth[onset - 1] >= 1.8:
        onset -= 1
    start = min(len(samples) - model.TAP_SAMPLES, max(0, (onset + 1) * BIN - 128))
    return start, "Erfasst"


def read_phrase(capture, period, cues, frames, reference):
    samples_per_beat = math.floor((period - 12) * model.BAND_HZ / 1000)
    results = []
    for cue in cues:
        label = cue["label"]
        if cue.get("skip"):
            results.append((label, "Übersprungen", None))
            continue
        left = round(cue["ms"] - period / 2 + 6)
        try:
            samples = capture.slice(frames, left, samples_per_beat)
        except ValueError:
            results.append((label, "Paketlücke", None))
            continue
        first, reason = tap_window(samples, reference, label)
        if first is None:
            results.append((label, reason, None))
        else:
            # Keep the exact cue-local window and the aligned host time together.
            results.append((label, reason, {
                "label": label, "start_ms": left + round(first * 1000 / model.BAND_HZ),
                "samples": samples[first:first + model.TAP_SAMPLES]}))
    return results


def require_id(value):
    model.require(isinstance(value, str) and ROUND_ID.fullmatch(value), "Ungültige Rhythmus-Runde.")
    return value


class BeatTraining:
    def __init__(self, path, capture, write):
        self.path, self.capture, self.write = path, capture, write
        self.path.mkdir(exist_ok=True)
        self.lock = Lock()
        self.saved = {}

    def read(self, path, default=None):
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default

    def list_sessions(self):
        paths = sorted(((path.stat().st_mtime_ns, path) for path in self.path.glob("*.session.json")), reverse=True)
        previous, self.saved = self.saved, {}
        for stamp, path in paths:
            old = previous.get(path)
            self.saved[path] = old if old and old[0] == stamp else (stamp, {"role": self.read(path)["role"], "path": path})
        return [record for _, record in self.saved.values() if record]

    def counts(self, record):
        return {label: sum(trial["label"] == label for trial in record["trials"]) for label in model.LABELS}

    def progress(self, round_id=None):
        with self.lock:
            return self.status(round_id)

    def status(self, round_id=None, sessions=None):
        sessions = self.list_sessions() if sessions is None else sessions
        training = [item for item in sessions if item["role"] == "train"]
        active = self.read(self.path / "active-model.json")
        initial = self.read(self.path / "provisional-model.json")
        last = next((item for item in sessions if item["role"] in ("train", "validation")), None)
        role = "train" if len(training) < 3 or last["role"] == "validation" else "validation"
        result = {"training_blocks": len(training), "next_role": role, "goal": ROUND_COUNT, "batch_size": BATCH_SIZE,
                  "model": "validated" if active else "provisional" if initial else None}
        if round_id:
            round_id = require_id(round_id)
            saved = self.read(self.path / (round_id + ".session.json"))
            pending = saved or self.read(self.path / (round_id + ".partial.json"))
            if pending:
                result.update({"counts": self.counts(pending), "role": pending["role"], "complete": bool(saved)})
            elif (self.path / (round_id + ".discarded.json")).is_file():
                result["discarded"] = True
        return result

    def update_model(self, raw, sessions):
        recent_training = [item["path"] for item in sessions if item["role"] == "train"][:8]
        role = raw["role"]
        if role == "train" and not (self.path / "active-model.json").is_file():
            initial = model.train_provisional([model.session(self.read(path)) for path in recent_training[:3]])
            self.write(self.path / "provisional-model.json", initial, replace=True)
            return {"message": "Vorläufiges Tipp-Modell gespeichert."}
        if role == "validation":
            try:
                training = [model.session(self.read(path)) for path in recent_training]
                fitted, report = model.train_sessions([*training, model.session(raw)])
            except ValueError as exc:
                return {"message": str(exc)}
            self.write(self.path / "active-model.json", fitted, replace=True)
            return {"message": "Tipp-Modell validiert, gespeichert und aktiviert.", "report": report}
        if role == "test":
            fitted = self.read(self.path / "active-model.json")
            return {"message": "Test ausgewertet.", "report": model.test(fitted, raw)}
        return {"message": "Trainingsblock gespeichert."}

    def record(self, payload):
        round_id, phrase = require_id(payload.get("round")), require_id(payload.get("phrase"))
        period = model.integer(payload.get("period_ms"), 330, 750, "Tempo außerhalb des Messbereichs.")
        role = payload.get("role")
        cues = payload.get("cues")
        mode = payload.get("mode")
        continuous = mode == "continuous-gesture"
        model.require(mode in (None, "single-gesture", "continuous-gesture"), "Ungültiger Aufnahmemodus.")
        target = ROUND_COUNT if continuous else LEGACY_ROUND_COUNT
        limit = BATCH_SIZE if mode else 10
        model.require(role in ("train", "validation", "test") and isinstance(cues, list) and 1 <= len(cues) <= limit,
                      "Ungültiger Rhythmus-Abschnitt.")
        for cue in cues:
            model.obj(cue)
            model.require(cue.get("label") in model.LABELS and type(cue.get("skip", False)) is bool,
                          "Ungültige Tipp-Geste.")
            model.integer(cue.get("ms"), 1, 8_000_000_000_000, "Ungültiger Klickzeitpunkt.")
        if mode:
            model.require(all(cue["label"] == cues[0]["label"] for cue in cues), "Pro Block ist eine Geste vorgesehen.")
        block = require_id(payload.get("block")) if continuous else None
        model.require(all(abs(b["ms"] - a["ms"] - period) < 5 for a, b in zip(cues, cues[1:])),
                      "Die Klickzeiten passen nicht zum Tempo.")
        partial = self.path / (round_id + ".partial.json")
        complete = self.path / (round_id + ".session.json")
        with self.lock:
            model.require(not (self.path / (round_id + ".discarded.json")).is_file(),
                          "Dieser Durchgang wurde zurückgesetzt. Lade das Beat-Training neu.")
            existing = self.read(complete) or self.read(partial)
            if existing and phrase in existing["receipts"]:
                return {**self.status(round_id), **existing["receipts"][phrase]}
            model.require(not complete.is_file(), "Diese Runde ist bereits abgeschlossen.")
            model.require(round(time() * 1000) - 24_000 <= cues[0]["ms"] < cues[-1]["ms"] + 1 <= round(time() * 1000),
                          "Der Abschnitt liegt außerhalb der aktuellen Bandaufnahme.")
            raw = existing or {"v": 1, "session_id": "tipp-" + round_id, "role": role,
                               "profile": TAP_PROFILE, "mode": mode, "trials": [], "receipts": {}}
            sessions = self.list_sessions()
            status = self.status(sessions=sessions)
            if continuous and raw.get("mode") == "single-gesture":
                raw["mode"] = mode
            model.require(raw["role"] == role and raw.get("mode") == mode and
                          (role != "test" or status["model"] == "validated") and
                          (role != "validation" or status["training_blocks"] >= 3), "Aufnahmerolle nicht verfügbar.")
            counts = self.counts(raw)
            previous_end = max((trial["start_ms"] + math.ceil(model.TAP_SAMPLES * 1000 / model.BAND_HZ)
                                for trial in raw["trials"]), default=0)
            label = cues[0]["label"]
            frames = self.capture.snapshot()
            cached = raw.get("baseline")
            if not continuous or not cached or cached["block"] != block:
                # The first batch measures the quiet lead-in. Later batches share it even
                # after those early samples fall outside the live capture buffer.
                quiet_at = round(cues[0]["ms"] - 1.7 * period)
                quiet = self.capture.slice(frames, quiet_at, model.BAND_HZ // 3)
                cached = {"block": block, "label": label, "period": period, "reference": noise_reference(quiet)}
                if continuous:
                    raw["baseline"] = cached
            model.require(cached["label"] == label and cached["period"] == period, "Der Rhythmusblock wurde geändert.")
            rows = []
            for label, why, window in read_phrase(self.capture, period, cues, frames, cached["reference"]):
                if window and window["start_ms"] >= previous_end and counts[label] < target:
                    window["trial_id"] = "t" + str(len(raw["trials"]) + 1)
                    raw["trials"].append(window)
                    counts[label] += 1
                    previous_end = window["start_ms"] + math.ceil(model.TAP_SAMPLES * 1000 / model.BAND_HZ)
                elif window:
                    why = "Klasse bereits voll" if counts[label] >= target else "Zeitfenster überlappt"
                rows.append({"label": label, "status": why})
            receipt = {"cues": rows}
            raw["receipts"][phrase] = receipt
            # Old receipts are bounded and persist for a retry of the latest few requests.
            if len(raw["receipts"]) > 24:
                del raw["receipts"][next(iter(raw["receipts"]))]
            finished = all(count == target for count in counts.values())
            if finished:
                model.session(raw)
                self.write(complete, raw)
                partial.unlink(missing_ok=True)
                sessions.insert(0, {"role": role, "path": complete})
                try:
                    receipt.update(self.update_model(raw, sessions))
                except (ValueError, OSError) as exc:
                    receipt["message"] = f"Runde gespeichert. Modell konnte nicht aktualisiert werden: {exc}"
                self.write(complete, raw, replace=True)
            else:
                self.write(partial, raw, replace=True)
            return {**self.status(round_id, sessions), **receipt}
