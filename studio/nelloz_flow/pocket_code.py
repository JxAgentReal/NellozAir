"""Prefix codes and held-out text cost for four thumb contacts."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import heapq
from pathlib import Path
import re
import string


MARKS = "0123"
FINGERS = ("Zeigefinger", "Mittelfinger", "Ringfinger", "Kleiner Finger")
LABELS = ("index", "middle", "ring", "little")
KEYS = "fghj"
LETTERS = string.ascii_lowercase + "äöüß" + string.digits + "-.,?!'&"
COMMANDS = ("<literal>", "<delete>")
TOKENS = re.compile(r"[a-zäöüß0-9]+(?:['-][a-zäöüß0-9]+)*")
CORPUS = Path(__file__).with_name("lexicon_data")
SPRINT = {
    "de": (
        "bin gleich da", "weiß ich nicht", "ich bin unterwegs", "warte kurz", "bis später", "danke dir",
        "kann ich machen", "ich melde mich", "alles gut", "klar gerne", "heute passt es", "ich bin fertig",
        "kannst du kurz warten", "kannst du mich anrufen", "ich brauche noch zeit", "ich komme etwas später",
        "ich bin auf dem weg", "ich bin gleich zurück", "ich kann gerade nicht", "das passt für mich",
        "wie sieht es aus", "ich sage dir bescheid", "soll ich dich abholen", "ich habe eine frage",
        "ruf mich bitte zurück", "wir sehen uns später", "ich stimme dir zu", "das weiß ich noch nicht",
        "ich habe es verstanden", "kannst du das wiederholen", "das klingt sehr gut", "bis morgen früh",
    ),
    "en": (
        "be there soon", "i don't know", "i am on my way", "wait a second", "see you later", "thank you",
        "i can do that", "i will text you", "all is well", "of course", "today works for me", "i am done",
        "can you wait a minute", "can you call me", "i need more time", "i will be a little late",
        "i am heading over now", "i will be right back", "i cannot talk right now", "that works for me",
        "how is it looking", "i will let you know", "should i pick you up", "i have a question",
        "please call me back", "we will see you later", "i agree with you", "i do not know yet",
        "i understand what you mean", "can you say that again", "that sounds really good", "see you tomorrow morning",
    ),
}


def index_code(index):
    return "".join(MARKS[(index // 4 ** shift) % 4] for shift in (2, 1, 0))


LITERAL = {char: index_code(i) for i, char in enumerate((*LETTERS, " ", "<shift>", "<erase>"))}


def prefix_codes(weights, alphabet=MARKS):
    queue = [(weight, n, word) for n, (word, weight) in enumerate(sorted(weights.items()))]
    heapq.heapify(queue)
    if len(queue) == 1:
        return {queue[0][2]: alphabet[0]}
    serial = len(queue) + 1
    children = 2 + (len(queue) - 2) % (len(alphabet) - 1)
    while len(queue) > 1:
        items = [heapq.heappop(queue) for _ in range(children)]
        heapq.heappush(queue, (sum(row[0] for row in items), serial, tuple(row[2] for row in items)))
        serial += 1
        children = len(alphabet)
    codes = {}

    def assign(node, prefix):
        if isinstance(node, str):
            codes[node] = prefix
        else:
            for mark, child in zip(alphabet, node):
                assign(child, prefix + mark)

    assign(queue[0][2], "")
    return codes


@lru_cache(maxsize=1)
def sprint_letters():
    order = "enistrahodulgmcwbkupfvyzjxqäöüß0123456789-.,?!'&"
    weights = {char: max(8, (len(order) - rank) ** 2) for rank, char in enumerate(dict.fromkeys(order))}
    weights.update({" ": 2100, "<shift>": 160, "<erase>": 120})
    return prefix_codes(weights, alphabet=MARKS[:2])


def words(text):
    return TOKENS.findall(text.lower().replace("’", "'"))


@lru_cache(maxsize=2)
def corpus(language):
    if language not in ("de", "en"):
        raise ValueError("Wähle Deutsch oder Englisch.")
    train, test = [], []
    seen = set()
    with (CORPUS / f"tatoeba-{language}.tsv").open(encoding="utf-8") as file:
        for line in file:
            fields = line.rstrip("\n").split("\t", 2)
            if len(fields) != 3:
                continue
            tokens = tuple(words(fields[2]))
            if not 3 <= len(tokens) <= 23 or tokens in seen:
                continue
            seen.add(tokens)
            digest = hashlib.blake2b(" ".join(tokens).encode(), digest_size=8).digest()
            (test if int.from_bytes(digest, "little") % 11 == 0 else train).append(tokens)
    return train, test


def build_book(sentences, capacity=1040):
    counts = Counter(token for seq in sentences for token in seq)
    grams = Counter(" ".join(seq[i:i + n]) for seq in sentences for n in (2, 3)
                    for i in range(len(seq) - n + 1))
    weighting = {word: count for word, count in counts.most_common(capacity * 3 // 4)}
    for phrase, count in grams.most_common(capacity // 4):
        weighting[phrase] = count * len(phrase.split())
    weighting["<literal>"] = max(10, sum(counts.values()) // 25)
    weighting["<delete>"] = max(10, sum(counts.values()) // 170)
    return prefix_codes(weighting)


@lru_cache(maxsize=2)
def book(language):
    return build_book(corpus(language)[0])


def sprint_book(language, alphabet=MARKS[:2]):
    if language not in SPRINT:
        raise ValueError("Wähle Deutsch oder Englisch.")
    weights = {phrase: 3 if i < 12 else 1 for i, phrase in enumerate(SPRINT[language])}
    weights["<delete>"] = 2
    codes = prefix_codes(weights, alphabet)
    # Keep every existing phrase on its learned code.
    command = codes["<delete>"]
    codes["<delete>"] = command + alphabet[0]
    codes["<literal>"] = command + alphabet[1]
    return codes


def literal_parts(token, codebook, letters=LITERAL):
    yield "Buchstabieren starten", codebook["<literal>"]
    for char in token:
        shift = letters["<shift>"] if char.isupper() else ""
        yield char, shift + letters[char.lower()]
    yield "Wort abschließen", letters[" "]


def literal_code(token, codebook, letters=LITERAL):
    return "".join(sequence for _, sequence in literal_parts(token, codebook, letters))


def sentence_plan(tokens, codebook, letters=LITERAL):
    if not tokens:
        return []
    length = len(tokens)
    best = [0] * (length + 1)
    steps = [None] * length
    for i in range(length - 1, -1, -1):
        word = tokens[i]
        code = codebook.get(word)
        if code is None:
            code = literal_code(word, codebook, letters)
        candidate = (len(code) + best[i + 1], 1, word, code)
        for size in (2, 3):
            phrase = " ".join(tokens[i:i + size])
            if i + size <= length and phrase in codebook:
                shortcut = codebook[phrase]
                option = (len(shortcut) + best[i + size], size, phrase, shortcut)
                if option[0] < candidate[0]:
                    candidate = option
        cost, count, text, code = candidate
        best[i] = cost
        steps[i] = (count, text, code)
    result = []
    i = 0
    while i < length:
        count, text, code = steps[i]
        result.append({"text": text, "code": code, "words": count, "literal": text not in codebook})
        i += count
    return result


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, item in enumerate(a, 1):
        next_row = [i]
        for j, other in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (item != other)))
        row = next_row
    return row[-1]


def text_score(expected, written, elapsed_seconds):
    truth, output = words(expected), words(written)
    if not truth or elapsed_seconds <= 0:
        raise ValueError("Für die Messung fehlen Zieltext oder Dauer.")
    reference, transcript = " ".join(truth), " ".join(output)
    word_errors = edit_distance(truth, output)
    char_errors = edit_distance(reference, transcript)
    return {"text_words": len(output), "expected_words": len(truth), "seconds": elapsed_seconds,
            "text_words_per_minute": 60 * len(output) / elapsed_seconds,
            "standard_wpm": 12 * len(transcript) / elapsed_seconds,
            "corrected_standard_wpm": 12 * max(0, len(reference) - char_errors) / elapsed_seconds,
            "word_error_rate": word_errors / len(truth), "character_error_rate": char_errors / len(reference),
            "exact": truth == output}


def evaluate(language):
    codes = book(language)
    train, test = corpus(language)
    total_words, total_characters, contacts, literals, shortcuts = 0, 0, 0, 0, 0
    curated = [0, 0, 0]
    for text in test:
        plan = sentence_plan(text, codes)
        cost = sum(len(step["code"]) for step in plan)
        total_words += len(text)
        total_characters += len(" ".join(text))
        contacts += cost
        literals += sum(step["literal"] for step in plan)
        shortcuts += sum(step["words"] for step in plan if step["words"] > 1)
        if not any(step["literal"] for step in plan):
            curated[0] += len(text)
            curated[1] += cost
            curated[2] += len(" ".join(text))
    def rates(words_count, contacts_count, chars):
        cost = contacts_count / max(1, words_count)
        return {"words": words_count, "contacts": contacts_count, "contacts_per_word": cost,
                "characters": chars, "contacts_per_second_for_standard_100_wpm": contacts_count * 500 / (60 * max(1, chars)),
                "contacts_per_second_for_100_words_per_minute": cost * 100 / 60,
                "ideal_words_per_minute_at_5_contacts_per_second": 300 / max(.001, cost)}
    sprint = sprint_book(language)
    sprint_four = sprint_book(language, alphabet=MARKS)
    sprint_phrases = SPRINT[language]
    phrase_characters = len(" ".join(sprint_phrases))
    return {"language": language, "unique_train_sentences": len(train), "unique_test_sentences": len(test),
            "dictionary_entries": len(codes) - len(COMMANDS), "literal_words": literals,
            "words_in_shortcuts": shortcuts, "all_sentences": rates(total_words, contacts, total_characters),
            "fully_in_dictionary": rates(*curated), "sprint_phrase_count": len(sprint_phrases),
            "sprint_two_fingers": rates(sum(len(p.split()) for p in sprint_phrases),
                                        sum(len(sprint[p]) for p in sprint_phrases), phrase_characters),
            "sprint_four_fingers": rates(sum(len(p.split()) for p in sprint_phrases),
                                         sum(len(sprint_four[p]) for p in sprint_phrases), phrase_characters)}


if __name__ == "__main__":
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {language: evaluate(language) for language in ("de", "en")}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
