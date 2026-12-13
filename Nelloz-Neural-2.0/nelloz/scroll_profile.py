"""Recognize a personally calibrated three-finger scroll grip from live sEMG."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from .calibration import _save_profile
from .fist import CHANNELS, MuscleFeatures


POSES = ("rest", "index", "middle", "triple")
INSTRUCTIONS = {
    "rest": "Lass die Hand locker und halte die Finger entspannt.",
    "index": "Berühre den Daumen nur mit dem Zeigefinger.",
    "middle": "Berühre den Daumen nur mit dem Mittelfinger.",
    "triple": "Berühre den Daumen gleichzeitig mit Zeige- und Mittelfinger.",
}
MIN_WINDOWS = 8
REPETITIONS = 3
UNRELIABLE = ("Die Drei-Finger-Geste war noch nicht sicher von den einzelnen Griffen zu unterscheiden. "
              "Das bisherige Scrollprofil bleibt aktiv. Wiederhole die Kalibrierung bei Bedarf.")


def _feature_row(row):
    return (isinstance(row, (list, tuple)) and len(row) == CHANNELS
            and all(type(value) in (float, int) and 0 <= value <= 12 for value in row))


def _distance(row, center, scales):
    return math.sqrt(sum(((value - reference) / scale) ** 2
                         for value, reference, scale in zip(row, center, scales)) / CHANNELS)


@dataclass(frozen=True)
class ScrollProfile:
    scales: tuple
    centers: dict

    def indicates_triple(self, feature):
        if not _feature_row(feature):
            return False
        triple = min(_distance(feature, center, self.scales) for center in self.centers["triple"])
        if triple > 2.2:
            return False
        other = min(_distance(feature, center, self.scales)
                    for pose in POSES[:-1] for center in self.centers[pose])
        return other - triple >= .85

    @classmethod
    def fit(cls, repeats):
        counts = {len(repeats.get(pose, ())) for pose in POSES}
        if len(counts) != 1 or not 2 <= min(counts) <= 6 or any(
                len(block) < MIN_WINDOWS or not all(_feature_row(row) for row in block)
                for pose in POSES for block in repeats[pose]):
            raise ValueError("Für jeden Scrollgriff werden mindestens zwei vollständige Aufnahmen benötigt.")

        for held_out in range(min(counts)):
            validation = cls._fit_blocks({pose: [block for index, block in enumerate(repeats[pose])
                                                 if index != held_out] for pose in POSES})
            for pose in POSES:
                block = repeats[pose][held_out]
                positives = sum(validation.indicates_triple(row) for row in block)
                if pose == "triple" and positives < .70 * len(block) or pose != "triple" and positives:
                    raise ValueError(UNRELIABLE)

        profile = cls._fit_blocks(repeats)
        if any(profile.indicates_triple(row) for pose in POSES[:-1] for block in repeats[pose] for row in block):
            raise ValueError(UNRELIABLE)
        return profile

    @classmethod
    def _fit_blocks(cls, blocks):
        # A prototype per repetition keeps both normal and palm-up click examples.
        # Scale variation within each hold, so the two postures do not hide separation.
        centers = {pose: tuple(tuple(median(row[c] for row in block) for c in range(CHANNELS))
                               for block in blocks[pose]) for pose in POSES}
        scales = tuple(max(.20, 1.4826 * median(
            abs(row[c] - center[c]) for pose in POSES
            for block, center in zip(blocks[pose], centers[pose]) for row in block
        )) for c in range(CHANNELS))
        return cls(scales, centers)

    def to_dict(self):
        return {"version": 1, "scales": self.scales, "centers": self.centers}

    @classmethod
    def from_dict(cls, data):
        try:
            scales, centers = data["scales"], data["centers"]
            if (type(data["version"]) is not int or data["version"] != 1 or not _feature_row(scales)
                    or min(scales) < .20 or not isinstance(centers, dict) or any(
                        not isinstance(centers.get(pose), (list, tuple)) or not 2 <= len(centers[pose]) <= 6
                        or not all(_feature_row(row) for row in centers[pose]) for pose in POSES)):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ValueError("Das Kalibrierprofil für Drei-Finger-Scrollen ist ungültig.") from None
        return cls(tuple(scales), {pose: tuple(map(tuple, centers[pose])) for pose in POSES})


def load_scroll_profile(path):
    if path and Path(path).is_file():
        return ScrollProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
    return None


class ScrollGrip:
    """Debounce matching windows and drop confirmation after a broken EMG stream."""

    STALE = .18

    def __init__(self, profile):
        self.profile = profile
        self.features = MuscleFeatures()
        self.clear()

    def clear(self):
        self.features.clear()
        self.active = False
        self._windows = 0
        self._last_feature = None

    def tick(self, now):
        if self._last_feature is not None and now - self._last_feature >= self.STALE:
            self.clear()
        return self.active

    def feed(self, event, now):
        self.tick(now)
        if self.features.sequence is not None and event.get("sequence") != self.features.sequence + 1:
            self.clear()
        feature = self.features.feed(event)
        if self.features.sequence is None:
            self.clear()
        elif feature is not None:
            self._last_feature = now
            self._windows = self._windows + 1 if self.profile.indicates_triple(feature) else 0
            self.active = self._windows >= 2
        return self.active


class ScrollCalibration:
    """Collect feature windows for four poses in three independently held repetitions."""

    SETTLE = .35
    CAPTURE_SECONDS = 1.15
    CONFIRM_TIMEOUT = 35

    def __init__(self, path, announce, apply_profile):
        self.path = Path(path)
        self.announce = announce
        self.apply_profile = apply_profile
        self.features = MuscleFeatures()
        self._reset()

    def _reset(self):
        self.active = False
        self._blocks = {pose: [] for pose in POSES}
        self._windows = []
        self._step = 0
        self._capture_from = None
        self._deadline = None
        self.features.clear()

    def _pose(self):
        return POSES[self._step % len(POSES)]

    def _prompt(self, now, prefix=""):
        self._deadline = now + self.CONFIRM_TIMEOUT
        round_index = self._step // len(POSES)
        pose = self._pose()
        instruction = INSTRUCTIONS[pose]
        if pose == "index" and round_index == 1:
            instruction = "Drehe die Handfläche wie beim Rechtsklick nach oben. " + instruction
        if pose == "triple" and round_index == 2:
            instruction += " Bewege den Unterarm während der Messung ein kleines Stück auf oder ab."
        self.announce(f"{prefix}Runde {round_index + 1} von {REPETITIONS}. {instruction} "
                      "Drücke Strg, Alt und R mit der anderen Hand. Halte den Griff anderthalb Sekunden.")

    def start(self, now):
        if self.active:
            return False
        self.active = True
        self._prompt(now, "Drei-Finger-Scrollen kalibrieren. ")
        return True

    def capture(self, now):
        if not self.active or self._capture_from is not None:
            return False
        if now >= self._deadline:
            self.tick(now)
            return False
        self._capture_from = now + self.SETTLE
        return True

    def feed(self, event, received):
        if (self._capture_from is not None and event.get("type") == "emg"
                and self._capture_from <= received < self._capture_from + self.CAPTURE_SECONDS):
            window = self.features.feed(event)
            if window is not None:
                self._windows.append(window)

    def tick(self, now):
        if not self.active:
            return
        if self._capture_from is None:
            if now >= self._deadline:
                self._reset()
                self.announce("Zeit für die Scrollkalibrierung abgelaufen. Das bisherige Profil bleibt aktiv.")
            return
        if now < self._capture_from + self.CAPTURE_SECONDS:
            return

        windows, self._windows = self._windows, []
        self._capture_from = None
        self.features.clear()
        if len(windows) < MIN_WINDOWS:
            self._prompt(now, "Zu wenige Muskelsignale. Wiederhole diese Position. ")
            return
        self._blocks[self._pose()].append(windows)
        self._step += 1
        if self._step < len(POSES) * REPETITIONS:
            self._prompt(now)
            return

        blocks = self._blocks
        self._reset()
        try:
            profile = ScrollProfile.fit(blocks)
            _save_profile(self.path, profile.to_dict())
        except ValueError as exc:
            self.announce(str(exc))
            return
        except OSError:
            self.announce("Das Scrollprofil konnte nicht gespeichert werden. Das bisherige Profil bleibt aktiv.")
            return
        self.apply_profile(profile)
        self.announce("Kalibrierung für Drei-Finger-Scrollen gespeichert.")

    def cancel(self):
        if self.active:
            self._reset()
            self.announce("Scrollkalibrierung abgebrochen. Das bisherige Profil bleibt aktiv.")
