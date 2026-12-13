"""Build compact Nelloz sentence pools from Tatoeba's per-language exports."""

import bz2
import csv
import re
import unicodedata

from .corpus import sentence_key
from .lexicon import DATA


def build(language, tag):
    seen = set()
    source = DATA / f"{tag}_sentences_detailed.tsv.bz2"
    target = DATA / f"tatoeba-{language}.tsv"
    pending = target.with_suffix(".tmp")
    with bz2.open(source, "rt", encoding="utf-8") as raw, pending.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t")
        writer.writerow(("id", "author", "sentence"))
        for line in raw:
            row = line.rstrip("\r\n").split("\t")
            if len(row) != 6 or row[1] != tag:
                continue
            text = unicodedata.normalize("NFC", row[2].strip())
            if not re.fullmatch(r"[a-zäöüß ]+(?:[,;:!?\.][a-zäöüß ]*)*", text, re.IGNORECASE):
                continue
            key = sentence_key(text)
            tokens = key.split()
            if len(tokens) != 5 or any(not 2 <= len(word) <= 24 for word in tokens) or key in seen:
                continue
            seen.add(key)
            writer.writerow((row[0], row[3] if row[3] != r"\N" else "", text))
    pending.replace(target)
    return len(seen)


if __name__ == "__main__":
    for language, tag in (("de", "deu"), ("en", "eng")):
        print(language, build(language, tag))
