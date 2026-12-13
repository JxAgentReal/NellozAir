"""Selection actions and desktop-only gesture sequences."""
from .controls import PRESS, RELEASE
from .keyboard_mode import DERIVED_DIRECTIONS
import time


COMMANDS = (
    ("copy", "Kopieren", "RRL", "C"),
    ("paste", "Einfügen", "RRM", "V"),
    ("cut", "Ausschneiden", "RLR", "X"),
    ("select_all", "Alles markieren", "RLL", "A"),
    ("undo", "Rückgängig", "LRL", "Z"),
    ("redo", "Wiederholen", "LRR", "Y"),
    ("fist_cut", "Faust einmal zum Ausschneiden", "RLM", None),
    ("native", "App-Kontextmenü", "RMR", None),
)
TAPS = {"tap", "singleTap", "click"}


class Editing:
    def __init__(self, desktop, popup, announce):
        self.desktop = desktop
        self.popup = popup
        self.announce = announce
        self.last_selection = self.pending_selection = self.target = None
        self.since = self.until = self.last_token = 0.
        self.prefix = ""
        self.middle_press = self.middle_token = None
        self.cut_target = None
        self.disabled = False

    def close(self):
        self.popup.close()
        self.target = None
        self.prefix = ""
        self.middle_press = None
        self.middle_token = None

    def clear(self):
        self.close()
        self.cut_target = self.pending_selection = None

    def show(self, target, now):
        if self.disabled:
            return False
        self.target = target
        self.last_selection = target
        self.until = now + 8
        self.last_token = 0.
        self.prefix = ""
        try:
            self.popup.show(COMMANDS, self.perform)
        except Exception as error:
            self.close()
            self.disabled = True
            self.announce(f"Bearbeitungsmenü konnte nicht angezeigt werden: {error}")
            return False
        return True

    def tick(self, now, ready):
        if self.target is not None:
            if now > self.until or self.desktop.edit_target() != self.target:
                self.close()
            else:
                if self.prefix and now - self.last_token > 1.25:
                    self.prefix = ""
                    self.popup.hint("")
                self.popup.tick(now)
        if self.cut_target is not None and (now > self.cut_target[1] or
                                            self.desktop.edit_target(selection=True) != self.cut_target[0]):
            self.cut_target = None
        selection = self.desktop.edit_target(selection=True)
        if selection is None:
            self.last_selection = None
        if selection != self.pending_selection:
            self.pending_selection, self.since = selection, now
        if ready and selection and selection != self.last_selection and now - self.since >= .20:
            self.show(selection, now)

    def click(self, side, now):
        if self.target is not None:
            self.token("R" if side == "right" else "L", now)
            return True
        selected = self.desktop.edit_target(selection=True) if side == "right" else None
        if selected is not None:
            return self.show(selected, now)
        return False

    def middle(self, event, now):
        if self.target is None or event.get("finger") != "middle":
            return False
        if event.get("synthetic"):
            return True
        kinds = {event.get("action"), event.get("derived")}
        if PRESS.intersection(kinds):
            self.middle_press = now
        if (TAPS.intersection(kinds) or
                RELEASE.intersection(kinds) and self.middle_press is not None and now - self.middle_press <= .30):
            self.middle_press = None
            if self.middle_token is None or now - self.middle_token >= .18:
                self.middle_token = now
                self.token("M", now)
        return True

    def dismiss_gesture(self, event):
        if self.target is None or event.get("finger") != "thumb" or event.get("synthetic"):
            return False
        value = DERIVED_DIRECTIONS.get(event.get("derived"), event.get("action"))
        if value == "left":
            self.close()
            return True
        return False

    def token(self, value, now):
        previous = self.prefix if now - self.last_token <= 1.25 else ""
        self.prefix, self.last_token, self.until = previous + value, now, now + 4
        for action, _, sequence, _ in COMMANDS:
            if sequence == self.prefix:
                self.perform(action)
                return
        if not any(sequence.startswith(self.prefix) for _, _, sequence, _ in COMMANDS):
            self.prefix = ""
        self.popup.hint(self.prefix)

    def perform(self, action):
        target = self.target
        self.close()
        if target is None or self.desktop.edit_target() != target:
            return
        if action == "native":
            self.desktop.native_context_menu(target)
        elif action == "fist_cut":
            if self.desktop.edit_target(selection=True) == target:
                self.cut_target = target, time.monotonic() + 10
                self.announce("Faust schneidet die aktuelle Auswahl einmal aus.")
        else:
            for name, _, _, key in COMMANDS:
                if action == name and key:
                    self.desktop.edit_shortcut(action, key, target)
                    return

    def fist(self):
        target, self.cut_target = self.cut_target, None
        self.close()
        if target and time.monotonic() <= target[1] and self.desktop.edit_target(selection=True) == target[0]:
            return self.desktop.cut_selected()
        return self.desktop.copy_selected()


class DictationGesture:
    def __init__(self):
        self.clear()

    def clear(self):
        self.moves = []

    def feed(self, event, now):
        if event.get("finger") != "thumb" or event.get("synthetic"):
            return False
        value = DERIVED_DIRECTIONS.get(event.get("derived"), event.get("action"))
        if value not in ("left", "right"):
            if value in ("up", "down"):
                self.clear()
            return False
        self.moves = [(direction, stamp) for direction, stamp in self.moves if now - stamp <= 1.20]
        if self.moves and (self.moves[-1][0] == value or now - self.moves[-1][1] < .09):
            return False
        self.moves.append((value, now))
        if [direction for direction, _ in self.moves[-3:]] == ["left", "right", "left"]:
            self.clear()
            return True
        return False
