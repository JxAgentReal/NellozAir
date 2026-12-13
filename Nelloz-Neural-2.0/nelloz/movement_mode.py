"""Use the band's forearm tilt to hold ordinary movement keys."""

import math

from .controls import angle_delta, forearm_angles


W, A, S, D = map(ord, "WASD")
KEY_ORDER = (W, A, S, D)
OPPOSITE = {W: S, A: D, S: W, D: A}


class MovementMode:
    NEUTRAL_SECONDS = .35
    NEUTRAL_SAMPLES = 8
    NEUTRAL_RANGE = 3.0
    STALE_SECONDS = .25
    CONFIRM_MAX_GAP = .10
    FILTER_SECONDS = .035
    PITCH_PRESS = 10.0
    PITCH_RELEASE = 6.0
    ROLL_PRESS = 13.0
    ROLL_RELEASE = 8.0

    def __init__(self, send_key, announce=None, *, invert_x=False, invert_y=False):
        self.send_key = send_key
        self.announce = announce or (lambda _: None)
        self.sign_x = -1 if invert_x else 1
        self.sign_y = -1 if invert_y else 1
        self.held = set()
        self.clear()

    @property
    def active(self):
        return self.foreground is not None

    @property
    def calibrated(self):
        return self.center is not None

    def enter(self, foreground, now):
        self.clear()
        if not foreground or self.held:
            return False
        self.foreground = foreground
        self.last_received = now
        self.announce("Für WASD den Unterarm kurz in der neutralen Haltung lassen.")
        return True

    def clear(self):
        """Release owned keys and require an explicit rearm."""
        self.foreground = None
        self.last_received = None
        self.last_stamp = None
        self.last_angles = None
        self.center = None
        self.neutral_origin = None
        self.neutral_started = None
        self.neutral_sum = None
        self.neutral_count = 0
        self.armed = False
        self._reset_clutch()
        self.release()

    def tick(self, now, foreground):
        if not self.active:
            self._set_keys(())
        elif foreground != self.foreground:
            self.clear()
            self.announce("WASD nach Fensterwechsel beendet.")
        elif now - self.last_received > self.STALE_SECONDS:
            self.clear()
            self.announce("WASD wegen unterbrochener Banddaten beendet.")
        elif not self.armed:
            self._set_keys(())

    def release(self):
        """Release the current pinch while keeping the mode and its calibration."""
        self.set_armed(False)

    def set_armed(self, armed):
        if self.armed != armed:
            self.armed = armed
            self._reset_clutch()
        if not armed:
            self._set_keys(())

    def _reset_clutch(self):
        self.locked = False
        self.lock_candidate = set()
        self.lock_since = None
        self.clutch_origin = self.last_angles
        self.filtered = (0.0, 0.0)

    def feed(self, event, now, foreground, *, armed=True, lock_after=None):
        """Track live orientation and hold a stable direction within one pinch."""
        self.tick(now, foreground)
        if not self.active:
            return
        self.set_armed(armed)
        if event.get("type") != "orientation":
            return
        stamp = event.get("at")
        valid_stamp = isinstance(stamp, (int, float)) and math.isfinite(stamp)
        if valid_stamp and self.last_stamp is not None and stamp <= self.last_stamp:
            return
        angles = forearm_angles(event.get("values", ())) if valid_stamp else None
        if angles is None:
            if self.locked:
                self.clear()
                self.announce("WASD wegen ungültiger Banddaten beendet.")
            return
        _, pitch, roll = angles
        if roll is None or abs(pitch) > 75:
            self.clear()
            self.announce("WASD wegen zu starker Armneigung beendet.")
            return
        elapsed = (stamp - self.last_stamp) * 1e-6 if self.last_stamp is not None else 0
        self.last_stamp = stamp
        self.last_received = max(now, self.last_received)
        self.last_angles = pitch, roll
        if self.armed and self.clutch_origin is None:
            self.clutch_origin = self.last_angles
        if not self.calibrated:
            self._sample_neutral(pitch, roll, now)
            return
        if not self.armed or self.locked:
            return
        origin = self.clutch_origin if lock_after is not None else self.center
        target = ((pitch - origin[0]) * self.sign_y,
                  angle_delta(roll, origin[1]) * self.sign_x)
        alpha = -math.expm1(-elapsed / self.FILTER_SECONDS)
        self.filtered = tuple(old + alpha * (new - old)
                              for old, new in zip(self.filtered, target))
        pitch, roll = self.filtered
        vertical = self._axis_key(pitch, W, S, self.PITCH_PRESS, self.PITCH_RELEASE)
        horizontal = self._axis_key(roll, A, D, self.ROLL_PRESS, self.ROLL_RELEASE)
        wanted = {vertical, horizontal} - {None}
        self._set_keys(wanted)
        if lock_after is not None:
            self._confirm_lock(wanted, now, elapsed, lock_after)

    def _confirm_lock(self, wanted, now, elapsed, lock_after):
        if not wanted or self.held != wanted:
            self.lock_candidate.clear()
            return
        if self.lock_candidate != wanted or elapsed > self.CONFIRM_MAX_GAP:
            self.lock_candidate = wanted
            self.lock_since = now
        elif now - self.lock_since >= lock_after:
            self.locked = True

    def _sample_neutral(self, pitch, roll, now):
        if self.neutral_origin is not None:
            dx = pitch - self.neutral_origin[0]
            dy = angle_delta(roll, self.neutral_origin[1])
            if max(abs(dx), abs(dy)) <= self.NEUTRAL_RANGE:
                self.neutral_sum[0] += dx
                self.neutral_sum[1] += dy
                self.neutral_count += 1
                if (now - self.neutral_started >= self.NEUTRAL_SECONDS
                        and self.neutral_count >= self.NEUTRAL_SAMPLES):
                    self.center = tuple(origin + total / self.neutral_count
                                        for origin, total in zip(self.neutral_origin, self.neutral_sum))
                    self.announce("WASD bereit.")
                return
        self.neutral_origin = pitch, roll
        self.neutral_started = now
        self.neutral_sum = [0.0, 0.0]
        self.neutral_count = 1

    def _axis_key(self, value, negative, positive, press, release):
        if value <= -(release if negative in self.held else press):
            return negative
        if value >= (release if positive in self.held else press):
            return positive
        return None

    def _set_keys(self, wanted):
        for key in KEY_ORDER:
            if key in self.held and key not in wanted and self.send_key(key, False) is not False:
                self.held.remove(key)
        for key in KEY_ORDER:
            if (key in wanted and key not in self.held and OPPOSITE[key] not in self.held
                    and self.send_key(key, True) is not False):
                self.held.add(key)
