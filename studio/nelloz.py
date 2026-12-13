"""Offline right-hand text entry, Python 3.10+."""
import argparse
import base64
import codecs
from contextlib import contextmanager
import itertools
import json
import os
from pathlib import Path
import re
import string
import subprocess
import sys
import tempfile
from typing import Protocol, Iterable
import unicodedata


DIGITS = "jkli"
KEYS = dict(zip(DIGITS, ("digit0", "digit1", "digit2", "digit3")))
KEYS.update(u="page", o="mode", p="confirm", m="delete", n="next",
            h="learn", **{",": "cancel", ".": "speech", "/": "quit", ";": "edit", "ö": "edit", "-": "quit"})
ACTIONS = set(KEYS.values()) - {"quit"}
CODES = ["".join(group) for group in itertools.product(DIGITS, repeat=3)]
LOWER = string.ascii_lowercase + "äöüß"
PAGES = (
    LOWER + " \n",
    string.ascii_uppercase + "ÄÖÜẞ" + " \n",
    string.digits + string.punctuation + "€„“”’–—…«»°§@".replace("@", "") + "\t",
)
SEED = [
    "Wie geht es?", "Wir gehen essen.", "Kannst du mir einen Stuhl bestellen?",
    "Kannst du mir einen Schreibtisch bringen?", "Kannst du mir helfen?",
    "Guten Morgen!", "Vielen Dank!", "How are you?", "How about yoga?",
    "Could you open the window?", "See you tomorrow.",
]
WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


def normalized(text):
    return unicodedata.normalize("NFC", text).lower()


def initials(text):
    return "".join(word[0] for word in WORD.findall(normalized(text)))


def match_rank(query, signature):
    if query == signature:
        return 0
    if signature.startswith(query):
        return 1
    remaining = iter(signature)
    if all(letter in remaining for letter in query):
        return 2
    return None


class Predictor(Protocol):
    def suggest(self, *, query: str, context: str, limit: int) -> Iterable[str]:
        """Return plain candidate strings. Called only for a nonempty query."""
        ...


class Lexicon:
    def __init__(self, path: Path | None, additional: Iterable[str] = ()):
        self.path = path
        self.corpus = list(dict.fromkeys([*SEED, *additional]))
        self.learned = {}
        if path is not None and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or any(
                not isinstance(values, list) or
                any(not isinstance(value, str) or not value.strip() for value in values)
                for values in data.values()
            ):
                raise ValueError("Kürzeldatei muss ein JSON-Objekt mit Listen aus Texten sein.")
            self.learned = data

    def learn(self, query, value):
        entries = list(dict.fromkeys([value, *self.learned.get(query, [])]))
        updated = {**self.learned, query: entries}
        if self.path is None:
            self.learned = updated
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                             dir=self.path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(updated, stream, ensure_ascii=False, indent=2)
            os.replace(tmp, self.path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        self.learned = updated

    def suggest(self, query):
        ranked = {}
        for shortcut, phrases in self.learned.items():
            rank = match_rank(query, shortcut)
            if rank is not None:
                for phrase in phrases:
                    ranked[phrase] = min(ranked.get(phrase, 9), rank if rank == 0 else rank + 1)
        for phrase in self.corpus:
            rank = match_rank(query, initials(phrase))
            first_word = WORD.search(normalized(phrase))
            if first_word and first_word.group().startswith(query):
                rank = min(rank if rank is not None else 9, 1)
            if rank is not None:
                ranked[phrase] = min(ranked.get(phrase, 9), rank + 1)
        return sorted(ranked, key=ranked.__getitem__)


class Session:
    """State machine shared by keyboard and future event transports."""

    def __init__(self, lexicon, predictor: Predictor | None = None):
        self.lexicon = lexicon
        self.predictor = predictor
        self.output = ""
        self.last = ""
        self.speech = False
        self.reset()

    def reset(self):
        self.mode = "exact"
        self.page = 0
        self.pending = ""
        self.draft = ""
        self.query = ""
        self.candidates = []
        self.selected = 0
        self.status = ""

    def refresh(self):
        self.selected = 0
        self.candidates = self.lexicon.suggest(self.query) if self.query else []
        if self.query and self.predictor is not None:
            try:
                additions = itertools.islice(
                    self.predictor.suggest(query=self.query,
                                           context=self.output, limit=10), 10)
                for phrase in additions:
                    if isinstance(phrase, str) and phrase.strip() and phrase not in self.candidates:
                        self.candidates.append(phrase)
            except Exception:
                self.status = "Vorhersageanbieter ausgefallen. Lokale Treffer bleiben verfügbar."

    def digit(self, digit):
        self.pending += DIGITS[digit]
        if self.mode == "exact" and self.page == len(PAGES):
            if len(self.pending) < 11:
                return
            value = 0
            for key in self.pending:
                value = value * 4 + DIGITS.index(key)
            self.pending = ""
            if value > 0x10ffff or 0xd800 <= value <= 0xdfff:
                self.status = "Ungültiger Unicode-Codepunkt."
                return
            self.draft += chr(value)
            return
        if len(self.pending) < 3:
            return
        index = CODES.index(self.pending)
        self.pending = ""
        if self.mode == "predict":
            if index < len(LOWER):
                self.query += LOWER[index]
                self.refresh()
            else:
                self.status = "Hier sind nur Buchstabencodes verfügbar."
        elif index < len(PAGES[self.page]):
            self.draft += PAGES[self.page][index]
        else:
            self.status = "Dieser Code ist auf der aktuellen Seite unbelegt."

    def feed(self, event):
        """Consume one v1 activation and return a confirmation, if any."""
        if not isinstance(event, dict) or type(event.get("v")) is not int or event["v"] != 1:
            raise ValueError("Ereignisversion 1 erwartet.")
        action = event.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError("Unbekannte Eingabeaktion.")
        self.status = ""
        if action.startswith("digit"):
            self.digit(int(action[-1]))
        elif action == "page" and self.mode == "exact":
            self.pending = ""
            self.page = (self.page + 1) % (len(PAGES) + 1)
        elif action == "mode":
            self.pending = ""
            self.mode = "exact" if self.mode == "predict" else "predict"
        elif action == "delete":
            if self.pending:
                self.pending = self.pending[:-1]
            elif self.mode == "predict":
                self.query = self.query[:-1]
                self.refresh()
            elif self.draft:
                self.draft = self.draft[:-1]
            else:
                self.output = self.output[:-1]
        elif action == "next" and self.mode == "predict" and self.candidates:
            self.selected = (self.selected + 1) % len(self.candidates)
        elif action == "edit" and self.mode == "predict" and self.candidates and not self.pending:
            self.draft += self.candidates[self.selected]
            self.query = ""
            self.candidates = []
            self.selected = 0
            self.mode = "exact"
        elif action == "cancel":
            self.reset()
            self.status = "Eingabe verworfen."
        elif action == "speech":
            self.speech = not self.speech
        elif action == "learn" and self.mode == "predict" and self.query and not self.pending:
            if not self.last.strip():
                self.status = "Zuerst einen Text bestätigen."
            else:
                try:
                    self.lexicon.learn(self.query, self.last)
                except OSError as error:
                    self.status = f"Kürzel konnte nicht gespeichert werden: {error}"
                else:
                    self.refresh()
                    self.status = ("Kürzel für diese Sitzung gelernt." if self.lexicon.path is None
                                   else "Kürzel lokal gespeichert.")
        elif action == "confirm":
            if self.pending:
                self.status = "Zuerst Zeichencode vervollständigen oder löschen."
                return None
            if self.mode == "predict":
                if not self.candidates:
                    self.status = "Keine Kandidaten. Kürzel ändern oder exakt eingeben."
                    return None
                self.draft += self.candidates[self.selected]
            if self.draft:
                self.last = self.draft
                self.output += self.last
                self.reset()
                self.status = "Bestätigt."
                return self.last
        return None


def visible(value):
    # Escape controls so input and provider strings cannot issue terminal commands.
    return "".join(char if char.isprintable() else repr(char)[1:-1] for char in value)


def display(session, *, reference=False):
    page = session.page
    if session.mode == "predict":
        label, chars = "Vorhersage", LOWER
    else:
        label = ("Klein", "Groß", "Zeichen", "Unicode")[page]
        chars = PAGES[page] if page < len(PAGES) else ""
    print(f"\n{label} · Code {session.pending or '–'} · Vorlesen {'an' if session.speech else 'aus'}")
    if reference and chars:
        cells = [f"{code}={visible(char) if char != ' ' else '␣'}" for code, char in zip(CODES, chars)]
        for start in range(0, len(cells), 8):
            print("  ".join(cells[start:start + 8]))
    elif reference:
        print("11 Stellen zur Basis 4: j=0 k=1 l=2 i=3, mit führenden Nullen")
    print(f"Text: {visible(session.output)}\nEntwurf: {visible(session.draft)}")
    if session.mode == "predict":
        print(f"Kürzel: {session.query}")
        for index in range(max(0, session.selected - 2), min(len(session.candidates), session.selected + 4)):
            marker = ">" if index == session.selected else " "
            print(f"{marker} {index + 1}/{len(session.candidates)} {visible(session.candidates[index])}")
    if session.status:
        print(visible(session.status))
    if reference:
        print("u Seite · o Modus · p Bestätigen · m Löschen · n Weiter · , Abbruch")
        print("h Kürzel lernen · ö/; Bearbeiten · . Vorlesen · - oder / Ende · ? Hilfe")
    sys.stdout.flush()


def posix_keys(fd):
    import select

    decoder = codecs.getincrementaldecoder(sys.stdin.encoding or "utf-8")(errors="replace")
    in_paste = False
    paste_end = b"\x1b[201~"
    tail = b""
    while byte := os.read(fd, 1):
        if in_paste:
            tail = (tail + byte)[-len(paste_end):]
            if tail == paste_end:
                in_paste = False
            continue
        if byte == b"\x1b":
            # Terminal shortcuts can otherwise leak printable action keys.
            decoder.reset()
            if not select.select([fd], [], [], 0.08)[0]:
                continue
            introducer = os.read(fd, 1)
            if introducer in (b"[", b"O"):
                sequence = b""
                while select.select([fd], [], [], 0.08)[0]:
                    part = os.read(fd, 1)
                    if not part:
                        return
                    if len(sequence) < 5:
                        sequence += part
                    if b"@" <= part <= b"~":
                        break
                if introducer == b"[" and sequence == b"200~":
                    in_paste = True
                    tail = b""
            continue
        yield from decoder.decode(byte)


@contextmanager
def input_keys(line_mode):
    if line_mode or not sys.stdin.isatty():
        yield (key for line in sys.stdin for key in line)
    elif os.name == "nt":
        import msvcrt
        def windows_keys():
            for key in iter(msvcrt.getwch, "\x03"):
                if key in ("\x00", "\xe0"):
                    msvcrt.getwch()
                else:
                    yield key
        yield windows_keys()
    else:
        import termios
        import tty
        fd = sys.stdin.fileno()
        previous = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        bracketed_paste = sys.stdout.isatty()
        try:
            if bracketed_paste:
                print("\x1b[?2004h", end="", flush=True)
            yield posix_keys(fd)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, previous)
            if bracketed_paste:
                print("\x1b[?2004l", end="", flush=True)


def speak_windows(value):
    script = ("Add-Type -AssemblyName System.Speech; "
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$b = [Convert]::FromBase64String([Console]::In.ReadToEnd()); "
              "$s.Speak([Text.Encoding]::UTF8.GetString($b))")
    command = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
    subprocess.run(["powershell.exe", "-NoProfile", "-EncodedCommand", command],
                   input=base64.b64encode(value.encode("utf-8")), check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learned", type=Path, default=Path.home() / ".nelloz" / "shortcuts.json")
    parser.add_argument("--corpus", type=Path, help="UTF-8-Textdatei, ein Eintrag pro Zeile")
    parser.add_argument("--line", action="store_true", help="Tastenfolge zeilenweise absenden")
    options = parser.parse_args(argv)
    try:
        corpus = options.corpus.read_text(encoding="utf-8-sig").splitlines() if options.corpus else []
        session = Session(Lexicon(options.learned, (line for line in corpus if line.strip())))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("Nelloz Neural Language")
    try:
        with input_keys(options.line) as keys:
            display(session, reference=True)
            for key in keys:
                if KEYS.get(key) == "quit":
                    break
                if key == "?":
                    display(session, reference=True)
                    continue
                if key not in KEYS:
                    continue
                old_view = (session.mode, session.page)
                confirmed = session.feed({"v": 1, "action": KEYS[key]})
                if key == "." and os.name != "nt":
                    session.speech = False
                    session.status = "Die eingebaute Sprachausgabe benötigt Windows."
                if confirmed is not None and session.speech:
                    try:
                        speak_windows(confirmed)
                    except (OSError, subprocess.CalledProcessError) as error:
                        session.status = f"Bestätigt. Vorlesen fehlgeschlagen: {error}"
                display(session, reference=old_view != (session.mode, session.page))
    except KeyboardInterrupt:
        pass
    print(f"Endtext: {visible(session.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
