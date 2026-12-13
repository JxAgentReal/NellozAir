"""Exclusive desktop, gesture keyboard and game input modes."""

import math

from .controls import PRESS, RELEASE
from .game_actions import GameActions
from .keyboard_mode import DERIVED_DIRECTIONS, KeyboardMode
from .movement_mode import MovementMode


GAME_RELEASE = RELEASE | {"partialRelease", "singleTap", "tap"}


class InputModes:
    GAME_DIRECTION_HOLD = .20
    GAME_TAP_SECONDS = .055

    def __init__(self, desktop, contacts, announce, announce_key, *, game_gain=12, game_bindings=None):
        self.desktop = desktop
        self.contacts = contacts
        self.announce = announce
        self.keyboard = KeyboardMode(desktop.key, announce_key)
        self.tap_keys = {}
        self.movement = MovementMode(self.movement_key, announce)
        self.actions = GameActions(self.start_game_key, game_bindings)
        self.event_at = 0.0
        self.game_gain = game_gain
        self.desktop_gain = contacts.pointer.gain
        self.mode = "desktop"
        self.window = None
        self.last_switch = -math.inf
        self.swipes = []

    def switch(self, target, now):
        prior = self.mode
        if target == self.mode:
            target = "desktop"
        self.contacts.clear()
        self.keyboard.clear()
        self.movement.clear()
        self.actions.clear()
        self.release_game_taps(now, all_keys=True)
        self.desktop.relative_mouse = False
        self.desktop.aim_suppressed = False
        self.swipes.clear()
        if prior == "desktop":
            self.desktop_gain = self.contacts.pointer.gain
        self.contacts.pointer.gain = self.desktop_gain
        self.window = self.desktop.foreground()
        if target == "game":
            if self.movement.enter(self.window, now):
                self.desktop.relative_mouse = True
                self.contacts.pointer.gain = self.game_gain
            else:
                target = "desktop"
        self.mode = target
        if target == "keyboard":
            self.keyboard.enter()
        elif target == "desktop" and prior != target:
            self.announce("Maus und Handschrift aktiv.")

    def tick(self, now):
        self.movement.tick(now, self.desktop.foreground() if self.mode == "game" else None)
        if self.mode == "game" and not self.movement.active:
            self.switch("desktop", now)
        self.release_game_taps(now, all_keys=self.mode != "game")
        if self.mode == "keyboard":
            foreground = self.desktop.foreground()
            if foreground != self.window:
                self.window = foreground
                self.keyboard.clear()

    def gesture_mode(self, event, now):
        if event.get("finger") != "thumb" or event.get("synthetic"):
            return None
        if now - self.last_switch < .4:
            return None
        action, derived = event.get("action"), event.get("derived")
        if action == "doubletap" or derived == "doubleTap":
            self.last_switch = now
            return "keyboard"
        if self.mode == "desktop":
            direction = DERIVED_DIRECTIONS.get(derived, action)
            self.swipes[:] = [(value, stamp) for value, stamp in self.swipes if now - stamp <= 1.15]
            if direction in ("up", "down"):
                if self.swipes and direction == self.swipes[-1][0]:
                    return None
                self.swipes.append((direction, now))
                if [value for value, _ in self.swipes[-3:]] == ["down", "up", "down"]:
                    self.last_switch = now
                    return "game"
        return None

    def gesture(self, event, now, *, emitted_at=None):
        if self.mode == "game" and (
                not self.movement.active or self.desktop.foreground() != self.window):
            self.switch("desktop", now)
            return
        if self.mode == "keyboard":
            self.keyboard.feed(event, now)
        elif self.mode == "game" and event.get("finger") == "thumb":
            self.event_at = now if emitted_at is None else emitted_at
            self.actions.feed(event, now)
        elif self.mode == "game" and event.get("finger") == "middle":
            if self.game_release(event):
                return
            actions = (event.get("action"), event.get("derived"))
            if (not self.movement.armed and PRESS.intersection(actions)
                    and not event.get("synthetic")):
                self.movement.set_armed(True)
                self.desktop.aim_suppressed = True
                self.contacts.pointer.reset()
        else:
            self.contacts.gesture(event, now)

    def movement_key(self, key, down):
        if key in self.tap_keys:
            return True
        return self.desktop.game_key(key, down)

    def start_game_key(self, key):
        if key in self.movement.held or key in self.tap_keys:
            return False
        if self.desktop.foreground() != self.window or not self.desktop.game_key(key, True):
            return False
        self.tap_keys[key] = self.event_at + self.GAME_TAP_SECONDS
        return True

    def release_game_taps(self, now, *, all_keys=False):
        for key, deadline in tuple(self.tap_keys.items()):
            if (all_keys or now >= deadline) and (
                    key in self.movement.held or self.desktop.game_key(key, False)):
                del self.tap_keys[key]

    def game_release(self, event):
        if (self.mode != "game" or event.get("finger") != "middle"
                or not GAME_RELEASE.intersection((event.get("action"), event.get("derived")))):
            return False
        if self.movement.armed:
            self.movement.release()
            if self.desktop.aim_suppressed:
                self.desktop.aim_suppressed = False
                self.contacts.pointer.reset()
        return True

    def motion(self, event, now):
        if self.mode == "game":
            self.movement.feed(event, now, self.desktop.foreground(), armed=self.movement.armed,
                               lock_after=self.GAME_DIRECTION_HOLD)
            if not self.movement.active:
                self.switch("desktop", now)
                return
            if self.desktop.aim_suppressed and self.movement.locked:
                self.desktop.aim_suppressed = False
                self.contacts.pointer.reset()
        if self.mode != "keyboard":
            self.contacts.motion(event, now)
