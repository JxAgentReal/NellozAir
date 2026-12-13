"""Short-window inference and command routing for experimental hand poses."""

from collections import deque
from pathlib import Path
import math

from .controls import angle_delta, forearm_angles


MODEL_PATH = Path(__file__).resolve().parents[1] / ".fastpath" / "hand-pose.npz"
POSES = ("point", "peace", "grip", "spread", "one", "two", "three",
         "little-tap", "ring-tap", "middle-snap", "wiggle", "curl-flow", "extend-flow")
HOLD = {"point": .35, "peace": .45, "grip": .40, "spread": .13,
        "one": .16, "two": .16, "three": .18, "little-tap": .0,
        "ring-tap": .0, "middle-snap": .0, "wiggle": .17,
        "curl-flow": .13, "extend-flow": .13}


class HandPoseDecoder:
    def __init__(self, path, reference):
        import numpy as np
        from .fist_transfer import CONTEXT as LEGACY_CONTEXT, RATE, StreamingFeatures, gelu

        self.np = np
        self.gelu = gelu
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive["poses"]) != POSES:
                raise ValueError("Das Handgestenmodell passt nicht zu FastPath.")
            if "temporal.weight" in archive:
                raise ValueError("Dieses experimentelle Zeitmodell ist nur für Offline-Vergleiche vorgesehen.")
            self.version = int(archive["version"]) if "version" in archive else 1
            shapes = {"thresholds": (len(POSES),)}
            if self.version == 2:
                from .hand_features import BANDS, CONTEXT, filters, model_input, recent_activity
                width = 2 * len(BANDS) * CONTEXT * 8
                shapes.update({"reference": (len(BANDS), 8), "trunk.0.weight": (144, width),
                               "trunk.0.bias": (144,), "trunk.1.weight": (144,), "trunk.1.bias": (144,),
                               "trunk.3.weight": (96, 144), "trunk.3.bias": (96,), "trunk.4.weight": (96,),
                               "trunk.4.bias": (96,), "poses.weight": (len(POSES), 96), "poses.bias": (len(POSES),)})
                if "blend" in archive:
                    old = {"0.weight": (96, 80), "0.bias": (96,), "2.weight": (64, 96), "2.bias": (64,),
                           "4.weight": (len(POSES), 64), "4.bias": (len(POSES),)}
                    shapes.update({"previous." + name: shape for name, shape in old.items()})
                    shapes["blend"] = (len(POSES),)
                self.model_input = model_input
                self.recent_activity = recent_activity
                if "activity-minimum" in archive:
                    shapes["activity-minimum"] = (len(POSES),)
            elif self.version == 1:
                shapes.update({"0.weight": (96, 80), "0.bias": (96,), "2.weight": (64, 96),
                               "2.bias": (64,), "4.weight": (len(POSES), 64), "4.bias": (len(POSES),)})
            else:
                raise ValueError("Unbekannte Handgestenmodell-Version.")
            if "practice-thresholds" in archive:
                shapes["practice-thresholds"] = (len(POSES),)
            self.weights = {name: archive[name] for name in shapes}
            if any(self.weights[name].shape != shape or not np.isfinite(self.weights[name]).all()
                   for name, shape in shapes.items()):
                raise ValueError("Das Handgestenmodell enthält ungültige Gewichte.")
            if "activity-minimum" in self.weights and (self.weights["activity-minimum"] < 0).any():
                raise ValueError("Das Handgestenmodell enthält ungültige Aktivitätsschwellen.")
        if self.version == 2:
            self.signal = StreamingFeatures(self.weights["reference"], coefficients=filters(RATE),
                                            context=CONTEXT, clip_features=False)
            self.reference_shift = self.weights["reference"][:2] - reference
            self.legacy_context = LEGACY_CONTEXT
        else:
            self.signal = StreamingFeatures(reference)

    def clear(self):
        self.signal.clear()

    def has_active_detector(self):
        return any(pose != "spread" and limit <= 1
                   for pose, limit in zip(POSES, self.weights["thresholds"]))

    def feed(self, event):
        features = self.signal.feed(event)
        if features is None:
            return None
        return self.predict(features)

    def linear(self, name, values):
        weights = self.weights[name + ".weight"]
        return self.np.einsum("i,oi->o", values, weights) + self.weights[name + ".bias"]

    def predict(self, features):
        if self.version == 1:
            flat = features.ravel()
            for layer in ("0", "2"):
                flat = self.np.maximum(0, self.linear(layer, flat))
            logits = self.linear("4", flat)
        else:
            spectral = self.np.clip(features, -1.5, 2.8)
            flat = self.model_input(spectral)
            for linear, norm in (("trunk.0", "trunk.1"), ("trunk.3", "trunk.4")):
                values = self.linear(linear, flat)
                centered = values - values.mean()
                scaled = centered / self.np.sqrt(self.np.mean(centered * centered) + 1e-5)
                flat = self.gelu(scaled * self.weights[norm + ".weight"] + self.weights[norm + ".bias"])
            logits = self.linear("poses", flat)
        probabilities = self.sigmoid(logits)
        if self.version == 2 and "blend" in self.weights:
            recent = features[-self.legacy_context:, :2]
            previous = self.np.clip(recent + self.reference_shift, -1.5, 2.8).ravel()
            for layer in ("previous.0", "previous.2"):
                previous = self.np.maximum(0, self.linear(layer, previous))
            older = self.sigmoid(self.linear("previous.4", previous))
            blend = self.weights["blend"]
            probabilities = blend * probabilities + (1 - blend) * older
        if "activity-minimum" in self.weights:
            probabilities = self.np.where(self.recent_activity(spectral) >= self.weights["activity-minimum"],
                                          probabilities, 0.)
        return probabilities

    def sigmoid(self, values):
        return 1 / (1 + self.np.exp(-self.np.clip(values, -35, 35)))

    def decode(self, probabilities, *, practice=False):
        if probabilities is None:
            return None
        thresholds = self.weights["thresholds"]
        if practice and "practice-thresholds" in self.weights:
            thresholds = self.weights["practice-thresholds"]
        return {pose for pose, value, limit in zip(POSES, probabilities, thresholds) if value >= limit}


class HandCommands:
    """Combine stable poses, timed pose sequences and trusted hardware contacts."""

    SEQUENCE_TIMEOUT = .55

    def __init__(self, dispatch):
        self.dispatch = dispatch
        self.clear()

    def clear(self):
        self.since = {}
        self.latches = set()
        self.last = {}
        self.taps = deque()
        self.close_started = None
        self.count = None
        self.roll = self.dial = None
        self.knob = False
        self.contacts = set()

    def emit(self, action, now, cooldown=.8):
        if now - self.last.get(action, -math.inf) < cooldown:
            return False
        self.last[action] = now
        self.dispatch(action)
        return True

    def tap(self, finger, now):
        if self.taps and self.taps[-1][0] == finger and now - self.taps[-1][1] < .16:
            return
        self.tick(now)
        prior = [f for f, _ in self.taps]
        if finger == "ring" and prior == ["little"]:
            # A second pinky/ring/middle/index/pinky gesture overlaps the
            # two-tap prefix. Keep it pending until its deadline.
            self.taps.append((finger, now))
            return
        sequence = ["little", "ring", "middle", "index", "little"]
        if finger == sequence[len(prior)] and prior == sequence[:len(prior)]:
            self.taps.append((finger, now))
            if len(self.taps) == len(sequence):
                self.taps.clear()
                self.emit("desktop", now)
            return
        self.taps.clear()
        if prior == ["little", "ring"]:
            self.emit("window-next", now)
        if finger == "little":
            self.taps.append((finger, now))

    def tick(self, now):
        if not self.taps:
            return
        if now - self.taps[-1][1] <= self.SEQUENCE_TIMEOUT:
            return
        pattern = [finger for finger, _ in self.taps]
        self.taps.clear()
        if pattern == ["little"]:
            self.emit("fullscreen", now)
        elif pattern == ["little", "ring"]:
            self.emit("window-next", now)

    def chord(self, held_fingers, now):
        if held_fingers != {"little", "ring", "middle", "index"}:
            self.close_started = None
            return
        if self.close_started is None:
            self.close_started = now
        elif self.close_started < math.inf and now - self.close_started >= .55:
            self.close_started = math.inf
            self.taps.clear()
            self.emit("window-close", now, 2)

    def hardware(self, event, now):
        finger = event.get("finger")
        if finger not in ("index", "middle", "ring", "little") or event.get("synthetic"):
            return False
        actions = {event.get("action"), event.get("derived")}
        prefix = [value for value, _ in self.taps]
        consumed = ((prefix == ["little", "ring"] and finger == "middle")
                    or (prefix == ["little", "ring", "middle"] and finger == "index"))
        if actions & {"press", "buttonPress", "buttonHold"}:
            self.contacts.add(finger)
        if actions & {"release", "buttonRelease", "buttonHoldRelease", "singleTap", "tap"}:
            self.contacts.discard(finger)
        if actions & {"singleTap", "tap"}:
            self.tap(finger, now)
        self.chord(self.contacts, now)
        return consumed

    def motion(self, quaternion, now):
        orientation = forearm_angles(quaternion)
        self.roll = orientation[2] if orientation else None
        if self.knob and self.roll is not None:
            if self.dial is None:
                self.dial = self.roll
            delta = angle_delta(self.roll, self.dial)
            if abs(delta) >= 13 and self.emit("volume-up" if delta > 0 else "volume-down", now, .085):
                self.dial = self.roll

    def feed(self, poses, now, *, palm_up=False, held_fingers=(), pointer_moving=False, confirmed=False):
        if poses is None:
            return
        for pose in self.since.keys() - poses:
            del self.since[pose]
            self.latches.discard(pose)
        for pose in POSES:
            if pose not in poses:
                continue
            start = self.since.setdefault(pose, now)
            if (not confirmed and now - start + 1e-8 < HOLD[pose]) or pose in self.latches:
                continue
            if pose == "point" and pointer_moving:
                continue
            self.latches.add(pose)
            if pose in ("ring-tap", "little-tap"):
                self.tap(pose.split("-", 1)[0], now)
            elif pose == "middle-snap" and not held_fingers:
                self.emit("undo", now)
            elif pose == "wiggle" and not held_fingers and not self.taps and self.count is None:
                self.emit("app-next", now, 1.3)
            elif pose in ("one", "two", "three"):
                previous = {"one": None, "two": "one", "three": "two"}[pose]
                if pose == "one" or (self.count and self.count[0] == previous and now - self.count[1] <= 1.3):
                    self.count = (pose, now)
                    if pose == "three":
                        self.count = None
                        self.emit("screenshot", now, 2)
            elif pose in ("point", "peace") and not held_fingers and self.count is None:
                self.emit("select" if pose == "point" else "cut", now, 1)
            elif pose in ("curl-flow", "extend-flow") and palm_up and not held_fingers and self.count is None:
                self.emit("zoom-in" if pose == "curl-flow" else "zoom-out", now, 1)
        if self.count and now - self.count[1] > 1.3:
            self.count = None
        # A compact grip arms the knob. EMG supplies the grip and the IMU
        # supplies direction. A close chord takes priority over volume.
        knob = "grip" in self.latches and not held_fingers and not self.taps
        if not knob:
            self.dial = None
        if knob and not self.knob:
            self.dial = self.roll
        self.knob = knob
