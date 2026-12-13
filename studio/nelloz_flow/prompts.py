"""German prompt plans and a local context model."""

from collections import Counter, defaultdict
from functools import lru_cache
import re
import random
import unicodedata
from .lexicon import candidates, curriculum, short_code


ALPHABET = "abcdefghijklmnopqrstuvwxyzäöüß"
ANCHOR = "h"
ANCHOR_PLAN = 5
ROWS = ("qwertzuiopü", "asdfghjklöä", "yxcvbnmß")
SHORTHAND = {"hallo": "hl", "vielleicht": "vlt", "verstanden": "vrstn",
             "kannst": "knnst", "nicht": "nt", "danke": "dnke"}
TRAIN = (
    "Hallo, guten Morgen.",
    "Danke für deine Hilfe.",
    "Kannst du heute kommen?",
    "Vielleicht später.",
    "Ich habe dich verstanden.",
    "Das geht nicht.",
)
TEST = (
    "Heute kannst du kommen.",
    "Hallo, ich habe deine Nachricht verstanden.",
    "Danke, ich bin gleich da.",
    "Vielleicht morgen.",
    "Heute probiere ich Zitronentee.",
)
SHORT = (
    "Hallo, danke.",
    "Kannst du morgen kommen?",
    "Vielleicht. Ich habe verstanden.",
    "Das geht nicht.",
)
SHORT_TEST = ("Hallo, kannst du kommen?", "Vielleicht nicht. Danke!", "Ich habe verstanden.")
EXPANDED = {
    "lex-de": (
        ("Quer über den Fluss zieht Nebel.", "Zwölf Gäste teilen frisches Gebäck.",
         "Rote Äpfel wachsen neben Birnen.", "Müde Kinder suchen bunte Muscheln.",
         "Sie öffnet leise das Fenster.", "Grüne Vögel hüpfen durch Zweige."),
        ("Gelbe Drachen fliegen nachts.", "Franz trägt sieben Körbe.", "Blaue Fische schwimmen rückwärts."),
    ),
    "lex-en": (
        ("Quick foxes jump over lazy dogs.", "Five bright stars shine above us.",
         "We watch the moon from our garden.", "She packed fresh bread and apples.",
         "Our train crosses icy bridges.", "Quiet children draw yellow flowers."),
        ("Small boats drift past rocks.", "Eight wolves chase rabbits.", "Clouds cover distant mountains."),
    ),
}
MORSE_LETTER_MODES = ("morse-de-alphabet", "morse-en-alphabet", "morse-de-quick", "morse-en-quick")
MORSE_MODES = ("morse-de-sentences", "morse-en-sentences", "morse-de-words", "morse-en-words", *MORSE_LETTER_MODES)
LEXICON_WORD_MODES = ("lex-de-words", "lex-en-words")
WORD_MODES = (*LEXICON_WORD_MODES, "morse-de-words", "morse-en-words", *MORSE_LETTER_MODES)
PHONE_MODES = ("swipe", "type", "short", *EXPANDED, "lex-de-short", "lex-en-short", *LEXICON_WORD_MODES)
MODES = (*PHONE_MODES, *MORSE_MODES, "air", "air-short")
START_WORDS = tuple(dict.fromkeys(w for sentence in TRAIN for w in re.findall("[a-zäöüß]+", sentence.lower())))

# Ordinary German phrases provide context before the user has written anything.
LANGUAGE_CORPUS = (
    *TRAIN,
    "guten morgen wie geht es dir", "guten abend wie war dein tag", "hallo wie geht es dir",
    "ich bin gleich da", "ich komme heute etwas später", "ich komme morgen wieder",
    "ich bin noch unterwegs", "ich bin gerade zu hause", "ich bin schon fertig",
    "ich möchte gerne wissen ob du heute zeit hast", "ich habe morgen zeit",
    "ich kann heute nicht kommen", "ich kann dir später helfen", "ich brauche noch etwas zeit",
    "ich habe eine kurze frage", "ich habe deine nachricht gelesen", "ich gebe dir noch bescheid",
    "kannst du mir kurz helfen", "kannst du mich morgen anrufen", "kannst du das bitte wiederholen",
    "kannst du mir das schicken", "kannst du heute früher kommen", "kannst du mir kurz schreiben",
    "vielen dank für deine hilfe", "danke für die schnelle antwort", "danke das hilft mir sehr",
    "es tut mir leid", "es ist alles in ordnung", "es geht mir gut", "das ist eine gute idee",
    "das klingt gut", "das habe ich nicht verstanden", "das funktioniert so schon gut",
    "ich habe alles verstanden", "ich bin damit einverstanden", "ich weiß es noch nicht",
    "vielleicht können wir uns morgen treffen", "vielleicht passt es dir am abend",
    "wir sehen uns später", "wir können das zusammen machen", "wir sind gleich fertig",
    "wann hast du zeit", "wann geht es los", "wie kann ich dir helfen", "wo bist du gerade",
    "bitte gib mir kurz bescheid", "warte bitte einen moment", "bis morgen und gute nacht",
    "alles klar bis später", "kein problem wir finden eine lösung", "das ist kein problem",
    "soll ich dich später anrufen", "sag mir bitte was du brauchst", "ich wünsche dir einen schönen tag",
    "wir treffen uns am bahnhof", "ich gehe kurz einkaufen", "ich nehme den nächsten bus",
    "soll ich das fenster öffnen", "ich hole mir etwas wasser", "ich möchte einen kaffee",
    "wir brauchen eine neue idee", "ich habe das heute schon gemacht",
    "ich freue mich auf morgen", "lass uns nachher darüber sprechen",
    "am wochenende habe ich mehr zeit", "morgen früh bin ich wieder da", "ich bin jetzt bereit",
    "kannst du mir die adresse geben", "ich suche noch den schlüssel", "ich brauche mein handy",
    "ich gehe jetzt schlafen", "bitte sag mir was passiert ist", "ich schicke dir gleich den link",
    "das klappt bei mir sehr gut", "wir machen später weiter", "bis gleich und danke",
    "lass uns um drei anfangen", "ich brauche einen termin", "das machen wir morgen",
    "ja gerne", "nein heute leider nicht", "ich kann am montag", "ich bin am freitag da",
)


def words(text):
    return re.findall("[a-zäöüß]+", unicodedata.normalize("NFC", text).lower())


def prompts(mode, role, position=0):
    if mode not in MODES or role not in ("train", "test"):
        raise ValueError("Unbekannter Trainingsmodus.")
    if mode in ("short", "air-short"):
        return SHORT_TEST if role == "test" else SHORT
    if mode in WORD_MODES:
        pool = curriculum(mode.split("-")[1], role)
        if not pool:
            raise ValueError("Die lokale Wortliste ist nicht installiert.")
        start = (position // 20) * 20
        return tuple(pool[(start + i) % len(pool)] for i in range(20))
    if mode.startswith("lex-"):
        return EXPANDED[mode.removesuffix("-short")][role == "test"]
    return TEST if role == "test" else TRAIN


def abbreviation(word):
    legacy = SHORTHAND.get(word)
    return legacy if legacy and len(legacy) <= 4 else short_code(word)


def spelling(word, mode):
    if mode.endswith("-short") or mode == "short":
        return abbreviation(word)
    return word


FRAMES = {
    "de": ("Jetzt kommt das Wort {}.", "Als nächstes schreiben wir {}.",
           "Heute lautet das Stichwort {}.", "Bitte lies das Wort {}."),
    "en": ("Please write the word {}.", "Today the keyword is {}.",
           "Now try the word {}.", "Please type this word {}."),
}

SENTENCE_PARTS = {
    "de": (
        "freundliche neugierige müde schnelle flinke geduldige fröhliche mutige junge alte ruhige vorsichtige geschickte",
        "Kinder Gärtner Katzen Hunde Krähen Lehrer Touristen Nachbarn Bäcker Förster Reisende Künstler Schüler Bauern Freunde Fotografen",
        "beobachten besuchen betrachten entdecken fotografieren verfolgen suchen bewundern finden begrüßen",
        "heimlich draußen morgens gerne manchmal selten oft neugierig zufällig heute plötzlich",
        "Enten Kaninchen Schmetterlinge Igel Eichhörnchen Füchse Vögel Libellen Hasen Tauben Raben Rehe Kraniche Störche Mäuse Wildgänse",
    ),
    "en": (
        "curious friendly sleepy happy quiet brave patient young old playful lively cautious cheerful clever",
        "children farmers cats dogs crows teachers tourists neighbors bakers rangers travelers artists students friends photographers",
        "watch visit discover photograph follow admire greet spot find notice",
        "quietly often sometimes rarely today outside eagerly suddenly secretly carefully",
        "ducks rabbits butterflies hedgehogs squirrels foxes birds dragonflies hares pigeons ravens deer cranes storks mice geese",
    ),
}

SENTENCE_FORMS = {
    "de": (
        "{adj} {subject} {verb} {adverb} {obj}",
        "{adverb} {verb} {adj} {subject} {obj}",
        "{subject} {verb} {adverb} {adj} {obj}",
        "Die {adj}n {subject} {verb} {obj}",
        "{subject} {verb} {adj} {obj} {adverb}",
    ),
    "en": (
        "{adj} {subject} {verb} {obj} {adverb}",
        "{adverb} {adj} {subject} {verb} {obj}",
        "{subject} {adverb} {verb} {adj} {obj}",
        "{subject} {verb} {adj} {obj} {adverb}",
        "The {adj} {subject} {verb} {obj}",
    ),
}


def random_sentence(language, rng, form):
    fields = ("adj", "subject", "verb", "adverb", "obj")
    values = {field: rng.choice(parts.split()) for field, parts in zip(fields, SENTENCE_PARTS[language])}
    text = form.format(**values)
    return text[0].upper() + text[1:] + "."


@lru_cache(maxsize=4)
def random_pool(language, role):
    former_train = (*TRAIN, *SHORT, *EXPANDED["lex-de"][0], *EXPANDED["lex-en"][0])
    former_test = (*TEST, *SHORT_TEST, *EXPANDED["lex-de"][1], *EXPANDED["lex-en"][1])
    excluded = set(words(" ".join(former_train if role == "test" else former_test)))
    return tuple(word for word in curriculum(language, role) if word not in excluded)


def random_prompts(mode, role, position, seed, version=3, corpus_sentences=()):
    language = "en" if mode.startswith(("lex-en", "morse-en")) else "de"
    rng = random.Random(f"{seed}:{position // 20}")
    if mode in MORSE_LETTER_MODES:
        return tuple(rng.sample(ALPHABET.removesuffix("ß"), 20))
    pool = random_pool(language, role)
    if not pool:
        raise ValueError("Die lokale Wortliste ist nicht installiert.")
    if mode in WORD_MODES:
        return tuple(rng.sample(pool, 20))
    if version >= 4:
        items = [*corpus_sentences, *rng.sample(pool, 10)]
    elif version == 2:
        sample = rng.sample(pool, 12)
        first, second = rng.sample(FRAMES[language], 2)
        items = [first.format(sample[0]), second.format(sample[1]), *sample[2:]]
    else:
        forms = rng.sample(SENTENCE_FORMS[language], 2)
        items = [random_sentence(language, rng, form) for form in forms]
        items.extend(rng.sample(pool, 10))
    rng.shuffle(items)
    return tuple(items)


def key_positions():
    return {
        key: ((11 - len(row)) / 22 + (i + .5) / 11, (j + .5) / 3)
        for j, row in enumerate(ROWS) for i, key in enumerate(row)
    }


class Language:
    """Interpolated character-prefix, bigram and trigram ranking."""

    def __init__(self, examples=()):
        self.unigram = Counter()
        self.bigram = defaultdict(Counter)
        self.trigram = defaultdict(Counter)
        for sample in (*LANGUAGE_CORPUS, *EXPANDED["lex-de"][0], *EXPANDED["lex-en"][0], *examples):
            seq = ["", "", *words(sample)]
            for a, b, target in zip(seq, seq[1:], seq[2:]):
                self.unigram[target] += 1
                self.bigram[b][target] += 1
                self.trigram[a, b][target] += 1
        self.lexicon = set(self.unigram)

    def context(self, text):
        return tuple((["", "", *words(text)])[-2:])

    def weight(self, word, context):
        a, b = context
        return (0.25 * self.unigram[word] + 4 * self.bigram[b][word] +
                13 * self.trigram[a, b][word])

    def suggestions(self, text, limit=4):
        parts = words(text)
        has_prefix = bool(text) and text[-1].lower() in ALPHABET and len(parts) > 0
        prefix = parts[-1] if has_prefix else ""
        context = self.context(" ".join(parts[:-1]) if has_prefix else text)
        candidates = [word for word in self.lexicon if word.startswith(prefix) and word != prefix]
        candidates.extend(word for word in self.dictionary(prefix) if word != prefix and word not in candidates)
        for word, abbreviation in SHORTHAND.items():
            if prefix == abbreviation and word not in candidates:
                candidates.append(word)
        candidates.sort(key=lambda word: (not prefix or prefix not in (SHORTHAND.get(word), short_code(word)),
                                          -self.weight(word, context), word))
        return [{"word": word, "replace": bool(prefix)} for word in candidates[:limit]]

    def dictionary(self, prefix):
        return candidates(prefix)

    def continuation(self, text):
        context = self.context(text)
        extension = []
        for _ in range(3):
            counts = self.trigram[context]
            if not counts or not context[-1]:
                break
            word, frequency = counts.most_common(1)[0]
            if frequency / counts.total() < 0.6 or word in extension:
                break
            extension.append(word)
            context = (context[-1], word)
        return " ".join(extension) if len(extension) > 1 else ""
