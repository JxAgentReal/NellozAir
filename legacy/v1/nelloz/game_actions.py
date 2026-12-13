"""Map deliberate thumb swipes to individual, configurable game keys."""

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from string import ascii_uppercase, digits

from .keyboard_mode import DERIVED_DIRECTIONS, DOUBLE_TAPS


DEFAULT_GAME_BINDINGS = {"up": 0x20, "down": ord("C"), "left": ord("R"), "right": ord("E")}
GAME_KEYS = {
    **{char: ord(char) for char in ascii_uppercase + digits},
    **{f"F{number}": 0x6F + number for number in range(1, 25)},
    "BACKSPACE": 0x08, "TAB": 0x09, "ENTER": 0x0D,
    "ESC": 0x1B, "ESCAPE": 0x1B, "SPACE": 0x20,
    "PAGEUP": 0x21, "PAGEDOWN": 0x22, "END": 0x23, "HOME": 0x24,
    "LEFT": 0x25, "UP": 0x26, "RIGHT": 0x27, "DOWN": 0x28,
    "ARROWLEFT": 0x25, "ARROWUP": 0x26, "ARROWRIGHT": 0x27, "ARROWDOWN": 0x28,
    "INSERT": 0x2D, "DELETE": 0x2E,
    "SHIFT": 0xA0, "LEFTSHIFT": 0xA0, "RIGHTSHIFT": 0xA1,
    "CTRL": 0xA2, "LEFTCTRL": 0xA2, "RIGHTCTRL": 0xA3,
    "ALT": 0xA4, "LEFTALT": 0xA4, "RIGHTALT": 0xA5,
}
VALID_VIRTUAL_KEYS = frozenset(GAME_KEYS.values()) | {0x10, 0x11, 0x12}


def validate_game_bindings(bindings):
    """Return all four validated directions, filling in omitted defaults."""
    if not isinstance(bindings, dict):
        raise ValueError("Das Spielprofil braucht ein JSON-Objekt mit Wischrichtungen.")
    result = DEFAULT_GAME_BINDINGS.copy()
    for direction, key in bindings.items():
        if direction not in result:
            raise ValueError(f"Unbekannte Wischrichtung im Spielprofil: {direction!r}.")
        if key is None:
            result[direction] = None
            continue
        virtual_key = GAME_KEYS.get(key.strip().upper()) if isinstance(key, str) else key
        if type(virtual_key) is not int or virtual_key not in VALID_VIRTUAL_KEYS:
            raise ValueError(f"Für {direction!r} ist eine einzelne bekannte Taste oder null nötig.")
        result[direction] = virtual_key
    return result


def load_game_bindings(path=None):
    if path is None:
        return DEFAULT_GAME_BINDINGS.copy()
    try:
        content = Path(path).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return DEFAULT_GAME_BINDINGS.copy()
    try:
        bindings = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Das Spielprofil ist kein gültiges JSON (Zeile {exc.lineno}).") from exc
    return validate_game_bindings(bindings)


def _counter(event, field):
    value = event.get(field)
    return value if type(value) is int and value >= 0 else None


@dataclass
class _Swipe:
    source: str
    stamp: int | None
    sequence: int | None
    received: float
    paired: bool = False

    def duplicates(self, other):
        return ((self.stamp is not None and self.stamp == other.stamp)
                or (self.sequence is not None and self.sequence == other.sequence))

    def separation(self, other):
        if self.stamp is not None and other.stamp is not None:
            return abs(self.stamp - other.stamp) / 1_000_000
        return abs(self.received - other.received)


class GameActions:
    LINKED_REPORTS = .18

    def __init__(self, send_key, bindings=None):
        self.send_key = send_key
        self.bindings = validate_game_bindings({} if bindings is None else bindings)
        self.clear()

    def clear(self):
        self._history = {direction: deque(maxlen=32) for direction in self.bindings}

    def feed(self, event, now):
        """Return whether this gesture belongs to the directional thumb bindings."""
        if event.get("type") != "gesture" or event.get("finger") != "thumb":
            return False
        raw, derived = event.get("action"), event.get("derived")
        if raw in DOUBLE_TAPS or derived in DOUBLE_TAPS:
            return False
        direction = DERIVED_DIRECTIONS.get(derived, raw)
        if direction not in self.bindings:
            return False
        key = self.bindings[direction]
        if key is not None and not event.get("synthetic"):
            source = "derived" if derived in DERIVED_DIRECTIONS else "raw"
            swipe = _Swipe(source, _counter(event, "at"), _counter(event, "sequence"), now)
            if self._new_swipe(direction, swipe):
                self.send_key(key)
        return True

    def _new_swipe(self, direction, swipe):
        history = self._history[direction]
        for previous in reversed(history):
            if swipe.duplicates(previous):
                if swipe.source != previous.source:
                    previous.paired = True
                    swipe.paired = True
                    history.append(swipe)
                return False
        candidates = [previous for previous in history
                      if previous.source != swipe.source and not previous.paired]
        previous = min(candidates, key=swipe.separation, default=None)
        if previous is not None and swipe.separation(previous) < self.LINKED_REPORTS:
            previous.paired = swipe.paired = True
        history.append(swipe)
        return not swipe.paired
