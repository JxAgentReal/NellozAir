"""Local dictionary and deterministic QWERTZ shorthand."""

from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import unicodedata


DATA = Path(__file__).with_name("lexicon_data")
FILES = {"de": "de_DE_frami.dic", "en": "en_US.dic"}


def short_code(word):
    remaining = word[1:]
    skeleton = re.sub("[aeiouäöü]", "", remaining)
    if len(word) <= 2:
        return word
    if not skeleton:
        return word[0] + word[-1]
    indices = sorted({0, len(skeleton)//2, len(skeleton)-1})
    if len(indices) >= len(word)-1:
        indices = indices[:len(word)-2]
    return word[0] + "".join(skeleton[i] for i in indices)


@lru_cache(maxsize=2)
def entries(language):
    path = DATA / FILES[language]
    if not path.is_file():
        return ()
    raw = path.read_bytes()
    try:
        lines = raw.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError:
        lines = raw.decode("iso-8859-1").splitlines()
    keys = set()
    for line in lines[1:]:
        fields = line.split()
        if fields:
            word = unicodedata.normalize("NFC", fields[0].split("/", 1)[0].lower())
            if re.fullmatch("[a-zäöüß]+", word):
                keys.add(word)
    return tuple(sorted(keys))


@lru_cache(maxsize=2)
def code_index(language):
    index = defaultdict(list)
    for word in entries(language):
        index[short_code(word)].append(word)
    return index


def candidates(text, limit=12):
    if not text:
        return ()
    found = {}
    for language in FILES:
        words = entries(language)
        i = bisect_left(words, text)
        for word in words[i:i+limit]:
            if word.startswith(text):
                found[word] = None
        if len(text) >= 2:
            matches = code_index(language).get(text, ())
            for word in sorted(matches, key=lambda w: (len(w), w))[:limit]:
                found[word] = None
    return found


@lru_cache(maxsize=4)
def curriculum(language, role):
    ranked = []
    for word in entries(language):
        if not 3 <= len(word) <= 16:
            continue
        key = hashlib.blake2s(word.encode(), digest_size=8).digest()
        if (key[0] % 8 == 0) == (role == "test"):
            ranked.append((key, word))
    return tuple(word for _, word in sorted(ranked))
