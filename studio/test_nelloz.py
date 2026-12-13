import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from nelloz import CODES, DIGITS, KEYS, LOWER, PAGES, Lexicon, Session


def query_keys(query):
    return "".join(CODES[LOWER.index(char)] for char in query)


def exact_keys(value):
    keys = []
    current_page = 0
    for char in value:
        options = [index for index, page in enumerate(PAGES) if char in page]
        page = current_page if current_page in options else next(iter(options), len(PAGES))
        keys.append("u" * ((page - current_page) % (len(PAGES) + 1)))
        current_page = page
        if page < len(PAGES):
            keys.append(CODES[PAGES[page].index(char)])
        else:
            keys.append("".join(DIGITS[(ord(char) >> shift) & 3] for shift in range(20, -1, -2)))
    return "".join(keys)


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "shortcuts.json"
        self.session = Session(Lexicon(self.path))

    def run_keys(self, keys):
        return [self.session.feed({"v": 1, "action": KEYS[key]}) for key in keys]

    def test_exacts_generated_round_trip(self):
        rng = random.Random(172)
        alphabet = "AaÄäß!?., 123\n–’😀é€\t"
        for trial in range(25):
            value = "".join(rng.choices(alphabet, k=40)) + chr(rng.randrange(0x10000, 0x110000))
            self.assertEqual(self.run_keys(exact_keys(value) + "p")[-1], value, trial)

    def test_local_prediction_collision_and_subsequence(self):
        self.session.lexicon.corpus.extend(["Quallen treiben heute westwärts.", "Quilts take hours worldwide."])
        self.run_keys("o" + query_keys("qhw"))
        self.assertEqual(self.session.candidates, ["Quallen treiben heute westwärts.", "Quilts take hours worldwide."])
        self.assertEqual(self.session.output, "")
        self.assertEqual(self.run_keys("np")[-1], "Quilts take hours worldwide.")
        self.run_keys("o" + query_keys("kdmesb"))
        self.assertEqual(len(self.session.candidates), 2)

    def test_edit_and_cancel(self):
        self.run_keys("o" + query_keys("wgx") + "m" + query_keys("e"))
        self.assertEqual(self.session.query, "wge")
        self.run_keys(";m" + exact_keys("!"))
        self.assertEqual(self.session.output, "")
        self.assertEqual(self.run_keys("p")[-1], "Wie geht es!")
        self.run_keys(exact_keys(" weg") + ",")
        self.assertEqual(self.session.output, "Wie geht es!")

    def test_learn_arbitrary_shortcut_persists(self):
        value = "Zwei Kisten an Tor 43."
        self.run_keys(exact_keys(value) + "po" + query_keys("äq") + "h")
        self.session = Session(Lexicon(self.path))
        self.run_keys("o" + query_keys("äq"))
        self.assertEqual(self.session.candidates, [value])

    def test_provider_and_rejected_events(self):
        class Provider:
            def suggest(self, *, query, context, limit):
                if query == "wge":
                    return ["Walk gently everywhere."]
                raise TimeoutError
        self.session.predictor = Provider()
        for event in (None, {"v": True}, {"v": 2}, {"v": 1, "action": []}):
            with self.assertRaises(ValueError):
                self.session.feed(event)
        self.run_keys("o" + query_keys("wge"))
        self.assertIn("Walk gently everywhere.", self.session.candidates)
        self.assertEqual(self.session.output, "")
        self.assertEqual(self.run_keys("nnp")[-1], "Walk gently everywhere.")

    def test_partial_code_cannot_confirm(self):
        self.run_keys(exact_keys("a") + "jp")
        self.assertEqual(self.session.output, "")
        self.assertEqual(self.run_keys("mp")[-1], "a")

    def test_cli_entrypoint(self):
        corpus = self.path.with_name("corpus.txt")
        corpus.write_text("Zebras observe quiet comets.\nZäune ordnen quer Chaos.\n", encoding="utf-8")
        keys = exact_keys("Grüße, れ!") + "po" + query_keys("zoqc") + "np/"
        result = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("nelloz.py")), "--line",
             "--learned", str(self.path), "--corpus", str(corpus)],
            input=keys, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"},
            capture_output=True, check=True,
        )
        self.assertIn("Endtext: Grüße, れ!Zäune ordnen quer Chaos.", result.stdout)


if __name__ == "__main__":
    unittest.main()
