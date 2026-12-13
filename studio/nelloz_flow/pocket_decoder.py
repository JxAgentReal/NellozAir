"""Rebuild Pocket text from the accepted sEMG events of a measured trial."""

from . import pocket_code as code
from .pocket_checked import CheckedGroups, checked_book


def decode_table(vocabulary):
    decoded = {sequence: value for value, sequence in vocabulary.items()}
    prefixes = {sequence[:length] for sequence in decoded for length in range(1, len(sequence))}
    return decoded, prefixes


class PocketText:
    def __init__(self, language, sprint, checked=False):
        vocabulary = checked_book(language) if checked else code.sprint_book(language) if sprint else code.book(language)
        letters = code.sprint_letters() if sprint else code.LITERAL
        self.words, self.word_prefixes = decode_table(vocabulary)
        self.characters, self.char_prefixes = decode_table(letters)
        self.groups = CheckedGroups(vocabulary) if checked else None
        self.text = []
        self.prefix = self.literal = ""
        self.spelling = self.shifted = False

    def command(self, word):
        if word == "<literal>":
            self.spelling = True
        elif word == "<delete>":
            if self.text:
                self.text.pop()
        elif word:
            self.text.extend(word.split(" "))

    def flush(self, stamp):
        if self.groups and not self.spelling and stamp is not None and self.groups.ready(stamp):
            self.command(self.groups.finish())

    def spelling_character(self, char):
        if char == " ":
            if self.literal:
                self.text.append(self.literal)
            self.literal = ""
            self.spelling = self.shifted = False
        elif char == "<shift>":
            self.shifted = True
        elif char == "<erase>":
            self.literal = self.literal[:-1]
        else:
            if self.shifted:
                char = "ẞ" if char == "ß" else char.upper()
            self.literal += char
            self.shifted = False

    def receive(self, event):
        label = event["label"]
        mark = code.MARKS[code.LABELS.index(label)] if label in code.LABELS else None
        if self.groups and not self.spelling:
            if (stamp := event.get("stamp")) is None:
                self.groups.invalid = True
                return
            self.flush(stamp)
            if not self.spelling:
                self.groups.append(mark, stamp)
                return
        if mark is None:
            self.prefix = ""
            return
        self.prefix += mark
        if self.spelling:
            char = self.characters.get(self.prefix)
            if char is not None:
                self.spelling_character(char)
                self.prefix = ""
            elif self.prefix not in self.char_prefixes:
                self.prefix = ""
            return
        word = self.words.get(self.prefix)
        if word:
            self.command(word)
            self.prefix = ""
        elif self.prefix not in self.word_prefixes:
            self.prefix = ""

    def transcript(self):
        return " ".join([*self.text, self.literal] if self.literal else self.text)


def decode_events(events, language, sprint, checked=False, end_stamp=None):
    decoder = PocketText(language, sprint, checked)
    for event in events:
        decoder.receive(event)
    decoder.flush(end_stamp)
    return decoder.transcript()
