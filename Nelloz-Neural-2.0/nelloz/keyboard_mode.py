"""Band gestures for a Windows keyboard with optional spoken key labels."""

from collections import deque
from dataclasses import dataclass

from .controls import PRESS, RELEASE


SHIFT, CONTROL, ALT, WINDOWS = 0x10, 0x11, 0x12, 0x5B
MODIFIERS = {CONTROL: "Strg", SHIFT: "Umschalt", ALT: "Alt", WINDOWS: "Windows",
             0xA3: "Strg rechts", 0xA1: "Umschalt rechts", 0xA5: "Alt Gr",
             0x5C: "Windows rechts"}
SHIFT_KEYS = {SHIFT, 0xA1}
HOME_PAGE = "Haupttastatur"
EDITING_PAGE = "Bearbeiten"
TEXT_NAVIGATION_PAGE = "Textnavigation"


@dataclass(frozen=True)
class Key:
    label: str
    virtual_key: int = 0
    text: str | None = None
    shifted: str | None = None
    extended: bool = False
    page: str | None = None
    modifier: bool = False
    shortcut: tuple[int, ...] = ()


def modifier(vk):
    return Key(MODIFIERS[vk], vk, modifier=True)


def letters(row):
    return tuple(Key(char, ord(char), char.lower(), char) for char in row)


def editing_key(label, char):
    return Key(label, ord(char), shortcut=(CONTROL,))


PAGES = {
    HOME_PAGE: (
        (Key("Enter", 0x0D), Key("Rücktaste", 0x08), Key("Tab", 0x09),
         Key("Entfernen", 0x2E, extended=True), Key("Escape", 0x1B), Key("Leertaste", 0x20, " ", " ")),
        (Key("Pfeil hoch", 0x26, extended=True), Key("Pfeil runter", 0x28, extended=True),
         Key("Pfeil links", 0x25, extended=True), Key("Pfeil rechts", 0x27, extended=True),
         Key("Pos eins", 0x24, extended=True), Key("Ende", 0x23, extended=True)),
        (modifier(CONTROL), modifier(SHIFT), modifier(ALT), modifier(WINDOWS),
         Key("Bild hoch", 0x21, extended=True), Key("Bild runter", 0x22, extended=True)),
        (Key("Buchstaben", page="Buchstaben"), Key("Funktionstasten", page="Funktionstasten"),
         Key("Zahlen", page="Zahlen"), Key("Satzzeichen", page="Satzzeichen"),
         Key("Systemtasten", page="Systemtasten"), Key("Kontextmenü", 0x5D, extended=True)),
    ),
    EDITING_PAGE: (
        (editing_key("Rückgängig", "Z"), editing_key("Wiederholen", "Y"),
         editing_key("Ausschneiden", "X"), editing_key("Kopieren", "C")),
        (editing_key("Einfügen", "V"), editing_key("Alles auswählen", "A"),
         editing_key("Suchen", "F"), editing_key("Speichern", "S"),
         Key(TEXT_NAVIGATION_PAGE, page=TEXT_NAVIGATION_PAGE)),
    ),
    TEXT_NAVIGATION_PAGE: (
        (Key("Ein Wort zurück", 0x25, extended=True, shortcut=(CONTROL,)),
         Key("Ein Wort weiter", 0x27, extended=True, shortcut=(CONTROL,)),
         Key("Ein Wort nach links markieren", 0x25, extended=True, shortcut=(CONTROL, SHIFT)),
         Key("Ein Wort nach rechts markieren", 0x27, extended=True, shortcut=(CONTROL, SHIFT))),
        (Key("Zeilenanfang", 0x24, extended=True), Key("Zeilenende", 0x23, extended=True),
         Key("Bis zum Zeilenanfang markieren", 0x24, extended=True, shortcut=(SHIFT,)),
         Key("Bis zum Zeilenende markieren", 0x23, extended=True, shortcut=(SHIFT,))),
        (Key("Dokumentanfang", 0x24, extended=True, shortcut=(CONTROL,)),
         Key("Dokumentende", 0x23, extended=True, shortcut=(CONTROL,)),
         Key("Bis zum Dokumentanfang markieren", 0x24, extended=True, shortcut=(CONTROL, SHIFT)),
         Key("Bis zum Dokumentende markieren", 0x23, extended=True, shortcut=(CONTROL, SHIFT))),
    ),
    "Buchstaben": (
        letters("ASDFGHJKL") + (Key("Ö", 0xC0, "ö", "Ö"), Key("Ä", 0xDE, "ä", "Ä")),
        letters("QWERTZUIOP") + (Key("Ü", 0xBA, "ü", "Ü"),),
        letters("YXCVBNM") + (Key("Eszett", 0xDB, "ß", "ẞ"),),
    ),
    "Funktionstasten": tuple(
        tuple(Key(f"F{number}", 0x6F + number) for number in range(first, first + 6))
        for first in (1, 7, 13, 19)
    ),
    "Zahlen": (
        tuple(Key(char, ord(char), char, shifted) for char, shifted in zip("12345", '!"§$%')),
        tuple(Key(char, ord(char), char, shifted) for char, shifted in zip("67890", "&/()=")),
        tuple(Key(f"Ziffernblock {digit}", 0x60 + digit) for digit in (7, 8, 9, 4, 5)),
        tuple(Key(f"Ziffernblock {digit}", 0x60 + digit) for digit in (6, 1, 2, 3, 0)),
        (Key("Ziffernblock Komma", 0x6E), Key("Ziffernblock Plus", 0x6B),
         Key("Ziffernblock Minus", 0x6D), Key("Ziffernblock Mal", 0x6A), Key("Ziffernblock Geteilt", 0x6F, extended=True)),
        (Key("Ziffernblock Enter", 0x0D, extended=True), Key("Num Lock", 0x90, extended=True)),
    ),
    "Satzzeichen": (
        (Key("Punkt", 0xBE, ".", ":"), Key("Komma", 0xBC, ",", ";"),
         Key("Minus", 0xBD, "-", "_"), Key("Plus", 0xBB, "+", "*"),
         Key("Rautenzeichen", 0xBF, "#", "'"), Key("Kleiner als", 0xE2, "<", ">")),
        (Key("Fragezeichen", text="?"), Key("Ausrufezeichen", text="!"), Key("Anführungszeichen", text='"'),
         Key("Klammer auf", text="("), Key("Klammer zu", text=")"), Key("Gleichheitszeichen", text="=")),
        (Key("At-Zeichen", text="@"), Key("Euro", text="€"), Key("Schrägstrich", text="/"),
         Key("Rückwärtiger Schrägstrich", text="\\"), Key("Senkrechter Strich", text="|"), Key("Tilde", text="~")),
        (Key("Eckige Klammer auf", text="["), Key("Eckige Klammer zu", text="]"),
         Key("Geschweifte Klammer auf", text="{"), Key("Geschweifte Klammer zu", text="}"),
         Key("Akut", 0xDD, "´", "`"), Key("Zirkumflex", 0xDC, "^", "°")),
        (Key("Dollar", text="$"), Key("Prozent", text="%"), Key("Und-Zeichen", text="&"),
         Key("Paragraf", text="§"), Key("Hoch zwei", text="²"), Key("Hoch drei", text="³")),
    ),
    "Systemtasten": (
        (Key("Einfügen", 0x2D, extended=True), Key("Druck", 0x2C, extended=True),
         Key("Pause", 0x13), Key("Rollen", 0x91), Key("Feststelltaste", 0x14),
         Key("Startmenü", WINDOWS, extended=True)),
        (modifier(0xA3), modifier(0xA1), modifier(0xA5), modifier(0x5C), Key("Alt einzeln", ALT)),
    ),
}

DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
DERIVED_DIRECTIONS = {"buttonUp": "up", "buttonDown": "down",
                      "buttonLeft": "left", "buttonRight": "right"}
TAPS = {"tap", "singleTap", "click"}
DOUBLE_TAPS = {"doubletap", "doubleTap"}
HOLD = {"buttonHold", "buttonHoldRelease"}
FINGER_INPUTS = PRESS | RELEASE | TAPS | HOLD
LINKED_EVENTS = .18
SHORT_PINCH = .45


class KeyboardMode:
    """Thumb swipes navigate, index selects, and middle resets or opens editing."""

    def __init__(self, send_key, announce=None):
        self.send_key = send_key
        self.announce = announce or (lambda _label: None)
        self.clear()

    def clear(self):
        """Drop all gesture and modifier state without emitting a key."""
        self.page = HOME_PAGE
        self.row = self.column = self.preferred_column = 0
        self.modifiers = []
        self.pressed_at = {}
        self.last_contact_end = {}
        self.recent_reports = {}
        self.last_editing_tap = -float("inf")
        self.seen = deque(maxlen=32)

    def enter(self):
        self.clear()
        self.announce(f"Tastatur. {self.selected.label}")

    @property
    def selected(self):
        return PAGES[self.page][self.row][self.column]

    def feed(self, event, now):
        """Consume a matching bridge gesture while the caller has keyboard mode active."""
        if event.get("type") != "gesture":
            return False
        finger, raw, derived = event.get("finger"), event.get("action"), event.get("derived")
        direction = DERIVED_DIRECTIONS.get(derived, raw)
        kinds = {raw, derived}
        synthetic = event.get("synthetic", False)
        is_swipe = finger == "thumb" and direction in DIRECTIONS
        is_contact = finger in ("index", "middle") and bool(kinds & FINGER_INPUTS)
        editing_tap = finger == "middle" and bool(kinds & DOUBLE_TAPS)
        if not (is_swipe or is_contact or editing_tap):
            return False

        band_time = event.get("at")
        sequence = event.get("sequence")
        if band_time or sequence is not None:
            identity = band_time, sequence, finger, raw, derived
            if identity in self.seen:
                return True
            self.seen.append(identity)
        if band_time:
            now = band_time / 1_000_000

        if is_swipe:
            source = "derived" if derived in DERIVED_DIRECTIONS else "raw"
            if not synthetic and self._new_report(direction, source, now):
                self._move(direction)
        elif finger == "middle" and 0 <= now - self.last_editing_tap < LINKED_EVENTS:
            return True
        elif editing_tap and not synthetic:
            self.last_editing_tap = now
            self.last_contact_end.update(dict.fromkeys(self.pressed_at, now))
            self.pressed_at.clear()
            self.modifiers.clear()
            self._show_page(EDITING_PAGE)
        elif is_contact:
            self._contact(finger, kinds, now, synthetic)
        return True

    def _new_report(self, name, source, now):
        previous = self.recent_reports.get(name)
        if previous is not None and previous[0] != source and 0 <= now - previous[1] < LINKED_EVENTS:
            return False
        self.recent_reports[name] = source, now
        return True

    def _move(self, direction):
        row_delta, column_delta = DIRECTIONS[direction]
        rows = PAGES[self.page]
        if row_delta:
            self.row = (self.row + row_delta) % len(rows)
            self.column = min(self.preferred_column, len(rows[self.row]) - 1)
        else:
            self.column = (self.column + column_delta) % len(rows[self.row])
            self.preferred_column = self.column
        self.announce(self.selected.label)

    def _contact(self, finger, kinds, now, synthetic):
        tapped = bool(kinds & TAPS)
        released = bool(kinds & RELEASE)
        if kinds & HOLD:
            self.pressed_at.pop(finger, None)
            self.last_contact_end[finger] = now
            return
        if not (tapped or released):
            if not synthetic:
                self.pressed_at.setdefault(finger, now)
            return

        pressed_at = self.pressed_at.pop(finger, None)
        previous_end = self.last_contact_end.get(finger, -float("inf"))
        if released or pressed_at is not None:
            self.last_contact_end[finger] = now
        if synthetic:
            return
        if pressed_at is not None:
            new_tap = 0 <= now - pressed_at < SHORT_PINCH
        else:
            source = "derived" if "singleTap" in kinds else "raw"
            new_tap = (tapped and now - previous_end >= LINKED_EVENTS
                       and self._new_report(finger, source, now))
        if new_tap:
            self._select() if finger == "index" else self._home()

    def _home(self):
        self.page = HOME_PAGE
        self.row = self.column = self.preferred_column = 0
        self.modifiers.clear()
        self.announce(f"Tastatur. {self.selected.label}")

    def _select(self):
        key = self.selected
        if key.page:
            self._show_page(key.page)
        elif key.modifier:
            self._toggle_modifier(key)
        else:
            self._send(key)

    def _show_page(self, page):
        self.page = page
        self.row = self.column = self.preferred_column = 0
        self.announce(f"{page}. {self.selected.label}")

    def _toggle_modifier(self, key):
        if key.virtual_key in self.modifiers:
            self.modifiers.remove(key.virtual_key)
            self.announce(f"{key.label} gelöst")
        else:
            self.modifiers.append(key.virtual_key)
            self.announce(f"{key.label} für nächste Taste")

    def _send(self, key):
        modifiers = key.shortcut or tuple(self.modifiers)
        chord = any(vk not in SHIFT_KEYS for vk in modifiers)
        if chord and not key.virtual_key:
            self.announce("Für Tastenkürzel eine Buchstaben-, Zahlen- oder Funktionstaste wählen")
            return
        text = None if chord else key.text
        if any(vk in SHIFT_KEYS for vk in modifiers) and key.shifted is not None and not chord:
            text = key.shifted
        self.modifiers.clear()
        if self.send_key(key.virtual_key, modifiers, text, key.extended) is False:
            self.announce(f"{key.label}. Windows-Eingabe konnte nicht gesendet werden")
