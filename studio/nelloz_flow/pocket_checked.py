"""A two-finger phrase code with an explicit pause and parity check."""

from itertools import groupby, product

from . import pocket_code as code


PAUSE_MS = 680
FIRST_CONTROL = "01011010"
SECOND_CONTROL = "10100101"


def checked_book(language):
    phrases = code.SPRINT.get(language)
    if phrases is None:
        raise ValueError("Wähle Deutsch oder Englisch.")
    blocks = ["".join(bits) for bits in product("01", repeat=6) if bits.count("1") % 2 == 0]
    blocks.sort(key=lambda seq: (max(sum(1 for _ in run) for _, run in groupby(seq)), seq))
    return {**dict(zip(phrases, blocks, strict=True)), "<literal>": FIRST_CONTROL,
            "<delete>": SECOND_CONTROL}


class CheckedGroups:
    """Keep the entire paused group intact, including rejected contacts."""

    def __init__(self, vocabulary):
        self.decoded = {bits: phrase for phrase, bits in vocabulary.items()}
        self.reset()

    def reset(self):
        self.bits = ""
        self.last = None
        self.invalid = False

    def ready(self, stamp):
        return self.last is not None and stamp - self.last >= PAUSE_MS

    def append(self, mark, stamp):
        self.last = stamp
        if mark in ("0", "1") and len(self.bits) < 8:
            self.bits += mark
        else:
            self.invalid = True

    def finish(self):
        if self.last is None:
            return None
        phrase = None if self.invalid else self.decoded.get(self.bits)
        self.reset()
        return phrase
