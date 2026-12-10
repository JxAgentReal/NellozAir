"""Calibrate and recognize full-hand clipboard gestures from raw band sEMG."""

import json
import math
from pathlib import Path
from statistics import median
import time

from .calibration import await_enter


POSES = ("rest", "fist", "open")
INSTRUCTIONS = {
    "rest": "Hand locker lassen und die Finger entspannt halten.",
    "fist": "Alle Finger zur Faust schließen.",
    "open": "Die ganze Hand aktiv öffnen, Finger ausstrecken und leicht spreizen.",
}
CHANNELS = 8
FRAME_VALUES = 16 * CHANNELS
BATCHES_PER_WINDOW = 8


class MuscleFeatures:
    def __init__(self):
        self.clear()

    def clear(self):
        self.sequence = None
        self.previous = None
        self.squares = [0.0] * CHANNELS
        self.count = 0
        self.batches = 0

    def feed(self, event):
        values = event.get("values")
        sequence = event.get("sequence")
        if not isinstance(sequence, int) or not isinstance(values, (tuple, list)) or len(values) != FRAME_VALUES:
            self.clear()
            return None
        if self.sequence is not None and sequence != self.sequence + 1:
            self.clear()
        self.sequence = sequence
        for offset in range(0, FRAME_VALUES, CHANNELS):
            sample = values[offset:offset + CHANNELS]
            if self.previous is not None:
                # First differences remove electrode offsets before measuring activity.
                for channel in range(CHANNELS):
                    delta = sample[channel] - self.previous[channel]
                    self.squares[channel] += delta * delta
                self.count += 1
            self.previous = sample
        self.batches += 1
        if self.batches < BATCHES_PER_WINDOW:
            return None
        feature = tuple(math.log1p(math.sqrt(value / self.count)) for value in self.squares)
        self.squares = [0.0] * CHANNELS
        self.count = self.batches = 0
        return feature


class FistProfile:
    def __init__(self, scales, centers):
        self.scales = scales
        self.centers = centers

    @classmethod
    def fit(cls, examples):
        centers = {
            pose: tuple(median(row[c] for row in examples[pose]) for c in range(CHANNELS))
            for pose in POSES
        }
        scales = tuple(max(.18, 1.4826 * median(
            abs(row[c] - centers[pose][c]) for pose in POSES for row in examples[pose]
        )) for c in range(CHANNELS))
        return cls(scales, centers)

    def classify(self, values):
        ranked = sorted((math.sqrt(sum(
            ((value - reference) / scale) ** 2
            for value, reference, scale in zip(values, self.centers[pose], self.scales)
        ) / CHANNELS), pose) for pose in POSES)
        best, pose = ranked[0]
        return pose if best <= 3.0 and ranked[1][0] - best >= .5 else None


def load_fist_profile(path):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        scales, centers = profile["scales"], profile["centers"]
        rows = (scales, *(centers[pose] for pose in POSES))
        if profile["version"] != 1 or any(len(row) != CHANNELS for row in rows):
            raise ValueError
        if not all(math.isfinite(value) for row in rows for value in row) or any(value <= 0 for value in scales):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Das Kalibrierprofil für Kopieren und Einfügen ist ungültig.") from None
    return FistProfile(tuple(scales), centers)


def calibrate_fist(band, destination):
    print("Band am rechten Handgelenk. Drücke bei Bedarf die Bandtaste kurz.", flush=True)
    while True:
        message = band.receive(.15)
        if message and message[1]["type"] == "error":
            raise RuntimeError(message[1]["message"])
        if message and message[1]["type"] == "emg":
            break
    repeats = {pose: [] for pose in POSES}
    for repetition in range(3):
        for pose in POSES:
            await_enter(band, f"Runde {repetition + 1}/3. {INSTRUCTIONS[pose]} Enter drücken und ruhig halten.")
            start = time.monotonic()
            features = MuscleFeatures()
            samples = []
            while time.monotonic() - start < 1.8:
                message = band.receive(.08)
                if message and message[0] >= start + .4 and message[1]["type"] == "emg":
                    feature = features.feed(message[1])
                    if feature is not None:
                        samples.append(feature)
            if len(samples) < 10:
                raise RuntimeError("Zu wenige Muskelsignale für die Kalibrierung.")
            repeats[pose].append(samples)
    for held_out in range(3):
        validation = FistProfile.fit({
            pose: [row for i, block in enumerate(blocks) if i != held_out for row in block]
            for pose, blocks in repeats.items()
        })
        for pose in POSES:
            samples = repeats[pose][held_out]
            if sum(validation.classify(row) == pose for row in samples) < .7 * len(samples):
                raise RuntimeError("Die Handpositionen waren nicht deutlich genug unterscheidbar. Wiederhole die Kalibrierung.")
    profile = FistProfile.fit({pose: [row for block in blocks for row in block] for pose, blocks in repeats.items()})
    destination = Path(destination)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps({
        "version": 1, "scales": profile.scales, "centers": profile.centers,
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(f"Kalibrierprofil für Kopieren und Einfügen gespeichert: {destination}", flush=True)


class ClipboardGestures:
    def __init__(self, desktop, profile):
        self.desktop = desktop
        self.profile = profile
        self.features = MuscleFeatures()
        self.clear()

    def reset_detection(self):
        self.features.clear()
        self.stable = self.candidate = None
        self.frames = 0
        self.saw_rest = False

    def clear(self):
        self.reset_detection()
        self.pending = None
        self.copied_sequence = None

    def feed(self, event, now):
        result = None
        if self.pending is not None:
            ticket, deadline = self.pending
            if now <= deadline:
                sequence = self.desktop.copy_result(ticket)
                if sequence is not None:
                    self.copied_sequence = sequence
                    self.pending = None
                    result = "copied"
            else:
                self.pending = None
        feature = self.features.feed(event)
        if feature is None:
            return result
        pose = self.profile.classify(feature)
        if pose != self.candidate:
            self.candidate, self.frames = pose, 1
        else:
            self.frames += 1
        if pose is None or self.frames < 3 or pose == self.stable:
            return result
        self.stable = pose
        if pose == "rest":
            self.saw_rest = True
        elif pose == "fist" and self.saw_rest:
            ticket = self.desktop.copy_selected()
            if ticket is not None:
                self.copied_sequence = None
                self.pending = (ticket, now + .65)
        elif pose == "open" and self.copied_sequence is not None:
            sequence, self.copied_sequence = self.copied_sequence, None
            if self.desktop.paste_clipboard(sequence):
                result = "pasted"
        return result
