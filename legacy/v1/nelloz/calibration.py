"""Calibrate palm orientation and the pointer axes for the band's fit."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
import time

from .controls import angle_delta, forearm_angles
from .pointer_profile import PointerProfile, _direction, _stable_pose, fit_pointer_profile


POINTER_POSES = (
    ("Ausgangsstellung", "Halte den Unterarm bequem nach vorn"),
    ("rechts", "Bewege den Unterarm aus der Mitte etwa fünfzehn Grad nach rechts"),
    ("Ausgangsstellung vor unten", "Führe den Unterarm zurück in die Mitte"),
    ("unten", "Bewege den Unterarm aus der Mitte etwa fünfzehn Grad nach unten"),
)


def _save_profile(destination, payload):
    destination = Path(destination)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                prefix=f".{destination.name}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_profile(path):
    profile = json.loads(path.read_text(encoding="utf-8"))
    try:
        down, up = profile["palm_down"], profile["palm_up"]
        if not (math.isfinite(down) and math.isfinite(up) and abs(angle_delta(up, down)) >= 60):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError("Das Profil passt nicht zur Handflächen-Kalibrierung. Erstelle es mit calibrate.") from None
    return down, up


def average_roll(samples):
    if len(samples) < 70:
        raise RuntimeError("Zu wenige stabile Ausrichtungsdaten empfangen.")
    angles = [math.radians(sample) for sample in samples]
    center = math.degrees(math.atan2(sum(map(math.sin, angles)), sum(map(math.cos, angles))))
    if max(abs(angle_delta(sample, center)) for sample in samples) > 15:
        raise RuntimeError("Halte den Unterarm für die Kalibrierung ruhig und waagerecht.")
    return center


def await_enter(band, prompt):
    ready = threading.Event()
    errors = []
    def read():
        try:
            input()
        except EOFError as error:
            errors.append(error)
        finally:
            ready.set()
    print(prompt, flush=True)
    threading.Thread(target=read, daemon=True).start()
    while not ready.is_set():
        band.receive(.06)
    if errors:
        raise errors[0]


def calibrate(band, destination):
    print("Band am rechten Handgelenk. Drücke bei Bedarf die Bandtaste kurz.", flush=True)
    while True:
        message = band.receive(.15)
        if message and message[1]["type"] == "error":
            raise RuntimeError(message[1]["message"])
        if message and message[1]["type"] == "orientation":
            break
    results = {}
    for key, pose in (("palm_down", "unten"), ("palm_up", "oben")):
        await_enter(band, f"Handfläche nach {pose} drehen. Enter drücken und zwei Sekunden ruhig halten.")
        start = time.monotonic()
        samples = []
        while time.monotonic() - start < 2:
            message = band.receive()
            if not message or message[0] < start + .4 or message[1]["type"] != "orientation":
                continue
            angles = forearm_angles(message[1]["values"])
            if angles and angles[2] is not None:
                samples.append(angles[2])
        results[key] = average_roll(samples)
    if abs(angle_delta(results["palm_up"], results["palm_down"])) < 60:
        raise RuntimeError("Die Handflächenpositionen lagen zu nah beieinander.")
    _save_profile(destination, results)
    print(f"Handflächenprofil gespeichert: {destination}")


def load_pointer_profile(path):
    if path and path.is_file():
        return PointerProfile.from_dict(json.loads(path.read_text(encoding="utf-8")))
    return None


def calibrate_pointer(band, destination):
    poses = []
    for _, instruction in POINTER_POSES:
        await_enter(band, instruction + ". Enter drücken und eine Sekunde ruhig bleiben.")
        start = time.monotonic()
        samples = []
        while time.monotonic() - start < 1:
            item = band.receive(.045)
            if not item:
                continue
            observed, event = item
            if event["type"] == "error":
                raise RuntimeError(event["message"])
            if observed >= start + .20 and event["type"] == "orientation":
                angles = forearm_angles(event["values"])
                if angles:
                    samples.append(angles)
        poses.append(samples)
    profile = fit_pointer_profile(poses[0], poses[1], poses[3], down_origin=poses[2])
    _save_profile(destination, profile.to_dict())
    print(f"Zeigerprofil gespeichert unter {destination}", flush=True)
    return profile


class PointerCalibration:
    """Capture spoken calibration poses on the normal band event loop."""

    SETTLE = .30
    CAPTURE_SECONDS = .70
    CONFIRM_TIMEOUT = 30

    def __init__(self, destination, announce, apply_profile):
        self.destination = Path(destination)
        self.announce = announce
        self.apply_profile = apply_profile
        self._reset()

    def _reset(self):
        self.active = False
        self._poses = []
        self._neutral = None
        self._samples = []
        self._capture_from = None
        self._confirmation_deadline = None

    def _prompt(self, now, prefix=""):
        self._confirmation_deadline = now + self.CONFIRM_TIMEOUT
        instruction = POINTER_POSES[len(self._poses)][1]
        confirmation = "Berühre Daumen und Mittelfinger kurz. Halte danach eine Sekunde ruhig."
        self.announce(f"{prefix}{instruction}. {confirmation}")

    def start(self, now):
        if self.active:
            return False
        self.active = True
        self._prompt(now, "Zeigerkalibrierung. ")
        return True

    def capture(self, now):
        if not self.active or self._capture_from is not None:
            return False
        if now >= self._confirmation_deadline:
            self.tick(now)
            return False
        self._capture_from = now + self.SETTLE
        return True

    def motion(self, event, received):
        if (self._capture_from is not None and event.get("type") == "orientation"
                and self._capture_from <= received < self._capture_from + self.CAPTURE_SECONDS):
            angles = forearm_angles(event["values"])
            if angles is not None:
                self._samples.append(angles)

    def tick(self, now):
        if not self.active:
            return
        if self._capture_from is None:
            if now >= self._confirmation_deadline:
                self._reset()
                self.announce("Zeit für die Zeigerkalibrierung abgelaufen. Das bisherige Profil bleibt aktiv.")
            return
        if now < self._capture_from + self.CAPTURE_SECONDS:
            return

        index = len(self._poses)
        samples, self._samples = self._samples, []
        self._capture_from = None
        try:
            if index < len(POINTER_POSES) - 1:
                center = _stable_pose(samples, POINTER_POSES[index][0])
                if index == 0:
                    self._neutral = center
                elif index == 1:
                    _direction(self._neutral, center, "rechts")
                self._poses.append(samples)
                self._prompt(now)
                return
            origin, right, down_origin = self._poses
            profile = fit_pointer_profile(origin, right, samples, down_origin=down_origin)
        except ValueError as exc:
            self._prompt(now, f"{exc} Wiederhole diese Position. ")
            return

        self._reset()
        try:
            _save_profile(self.destination, profile.to_dict())
        except OSError as exc:
            self.announce(f"Das Zeigerprofil konnte nicht gespeichert werden. Das bisherige Profil bleibt aktiv. {exc}")
            return
        self.apply_profile(profile)
        self.announce("Zeigerkalibrierung gespeichert.")

    def cancel(self):
        if self.active:
            self._reset()
            self.announce("Zeigerkalibrierung abgebrochen. Das bisherige Profil bleibt aktiv.")
