"""Read attributed five-word examples from the local Tatoeba export."""

import csv
from functools import lru_cache
import hashlib
import re
import unicodedata

from .lexicon import DATA


def sentence_key(text):
    return " ".join(re.findall("[a-zäöüß]+", unicodedata.normalize("NFC", text).lower()))


@lru_cache(maxsize=4)
def sentences(language, role):
    path = DATA / f"tatoeba-{language}.tsv"
    if not path.is_file():
        return ()
    result = []
    with path.open(encoding="utf-8", newline="") as stream:
        for entry in csv.DictReader(stream, delimiter="\t"):
            key = sentence_key(entry["sentence"])
            is_test = hashlib.blake2s(key.encode(), digest_size=1).digest()[0] % 8 == 0
            if is_test == (role == "test"):
                result.append((key, entry["sentence"], entry["id"], entry["author"]))
    return tuple(result)
