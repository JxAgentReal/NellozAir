"""Passive observer of authenticated, firmware-decoded band events."""
import math

from .schema import Gesture


class NeuralInput:
    def __init__(self):
        self.clear()

    def clear(self):
        self.started = None
        self.sum = 0.
        self.last = None

    def feed(self, event, now):
        kind = event.get("type")
        if self.started is not None and now - self.started > 1.4:
            self.clear()
        if kind == "gyro" and self.started is not None:
            values = event.get("values", ())
            stamp = event.get("at")
            if (isinstance(stamp, (int, float)) and len(values) == 3
                    and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)):
                previous = self.last
                self.last = stamp
                if previous is not None and 0 < stamp - previous <= 55_000:
                    self.sum += values[0] * .07 * (stamp - previous) / 1e6
            return None
        if kind != "gesture" or event.get("finger") != "thumb" or event.get("synthetic"):
            return None
        edges = {event.get("action"), event.get("derived")}
        if {"press", "buttonPress"} & edges:
            if self.started is None:
                self.clear()
                self.started = now
            return None
        if {"up", "down", "left", "right", "buttonUp", "buttonDown", "buttonLeft", "buttonRight",
            "tap", "singleTap", "doubletap", "doubleTap"} & edges:
            self.clear()
            return None
        if self.started is None or not {"release", "buttonRelease", "buttonHoldRelease"} & edges:
            return None
        duration, movement = now - self.started, self.sum
        self.clear()
        if not .24 <= duration <= 1.4:
            return None
        sign = (1 if movement > 0 else -1) if abs(movement) >= 2.3 else 0
        # Firmware doesn't expose a calibrated physical-gesture probability.
        return Gesture("rotation" if sign else "thumb_hold", "real_band", None, duration,
                       min(abs(movement) / 50, 5.), sign)


class ExperimentalMotion:
    """Optional small-motion filter for the existing angular pointer."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.noise = .018
        self.velocity = (0., 0.)
        self.filtered = (0., 0.)

    def step(self, dx, dy, now):
        dt = .008 if self.last is None else min(.04, max(.002, now - self.last))
        self.last = now
        speed = math.hypot(dx, dy) / dt
        if speed < 9:
            self.noise += (min(.08, math.hypot(dx, dy)) - self.noise) * .022
        dead = min(.085, max(.012, self.noise * 1.5))
        blend = 1 - math.exp(-dt * (18 + min(speed, 120) * .75))
        x, y = self.filtered
        vx, vy = self.velocity
        self.filtered = x + blend * (dx - x), y + blend * (dy - y)
        self.velocity = vx + blend * (dx / dt - vx), vy + blend * (dy / dt - vy)
        if math.hypot(dx, dy) < dead and math.hypot(*self.velocity) < 12:
            return 0., 0.
        gain = .65 + .52 * min(1., math.hypot(*self.velocity) / 110)
        return self.filtered[0] * gain, self.filtered[1] * gain
