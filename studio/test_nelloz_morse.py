from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from nelloz_flow import morse, signal
from nelloz_flow.service import Flow
from test_nelloz_flow import FixtureBand, frames, samples


class MorseTests(unittest.TestCase):
    def test_prefix_codes_and_international_pause_decoder(self):
        codes = morse.fast_alphabet()
        self.assertEqual(set(codes), set(morse.LETTERS + " "))
        sequences = sorted(codes.values())
        self.assertFalse(any(b.startswith(a) for a, b in zip(sequences, sequences[1:])))
        decoder = morse.Message("fast")
        for i, symbol in enumerate("".join(codes[letter] for letter in "DAS IST")):
            decoder.input(symbol, i * 150)
        self.assertEqual(decoder.state()["text"], "DAS IST")
        self.assertEqual(decoder.state()["pending"], "")
        self.assertEqual([codes[c] for c in "SOS"], [p["code"] for p in morse.practice_code("sos", "fast")])

        decoder = morse.Message("letters")
        for i, symbol in enumerate(morse.MORSE["A"]):
            decoder.input(symbol, i * 150)
        self.assertEqual(decoder.state()["text"], "")
        decoder.flush(1000)
        self.assertEqual(decoder.state()["text"], "A")
        decoder.flush(1700)
        decoder.input(".", 1900)
        decoder.flush(2600)
        self.assertEqual(decoder.state()["text"], "A E")
        self.assertEqual(["...", "---", "..."], [p["code"] for p in morse.practice_code("sos", "letters")])

    def test_partial_letter_is_discarded_after_interrupt_or_long_pause(self):
        codes = morse.fast_alphabet()
        decoder = morse.Message("fast")
        decoder.input(codes["9"][0], 150)
        self.assertTrue(decoder.state()["pending"])
        decoder.discard_partial()
        self.assertFalse(decoder.state()["pending"])
        decoder.input(codes["9"][0], 300)
        decoder.flush(2100)
        self.assertFalse(decoder.state()["pending"])
        for i, symbol in enumerate(codes["E"]):
            decoder.input(symbol, 2200 + i * 150)
        self.assertEqual(decoder.state()["text"], "E")

    def test_contacts_of_equal_duration_classify_as_two_symbols(self):
        device = FixtureBand()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "morse-model.json"
            recognizer = morse.MorseInput(device, path)
            now = device.data[-1][2]
            with patch("nelloz_flow.signal.unix_ms", return_value=now):
                sid = recognizer.arm("owner", "fast", True, False)["id"]

            def tap(channel, seed):
                contact = samples(384, seed)
                wave = 540 * np.sin(np.arange(len(contact)) * 1.35)
                contact[:, channel:channel + 3] = (32768 + wave[:, None]).astype(np.uint16)
                raw = np.vstack((samples(96, seed), contact, samples(2048, seed + 1)))
                device.data += frames(raw, first=len(device.data))
                with patch("nelloz_flow.signal.unix_ms", return_value=device.data[-1][2]):
                    return recognizer.poll("owner", sid)

            for i, cue in enumerate(morse.CALIBRATION_ORDER):
                result = tap(0 if cue == "." else 5, i)
                if i + 1 < len(morse.CALIBRATION_ORDER):
                    self.assertEqual(result["cue"], morse.CALIBRATION_ORDER[i + 1])
            self.assertTrue(result["check"]["accepted"])
            self.assertTrue(morse.MorseInput(device, path).ready())
            saved = path.read_bytes()
            device.data += frames(samples(1024, 20), first=len(device.data))
            with patch("nelloz_flow.signal.unix_ms", return_value=device.data[-1][2]):
                sid = recognizer.arm("owner", "fast", False, False, verify=True)["id"]
                result = recognizer.poll("owner", sid, missed=0)
                self.assertEqual(result["verification"], [{"expected": morse.CHECK_ORDER[0], "detected": "missed"}])
            device.data += frames(samples(1024, 39), first=len(device.data))
            for i, cue in enumerate(morse.CHECK_ORDER[1:]):
                result = tap(0 if cue == "." else 5, 40 + i)
            expected = [{"expected": c, "detected": c} for c in morse.CHECK_ORDER]
            expected[0]["detected"] = "missed"
            self.assertEqual(result["verification"], expected)
            self.assertEqual(path.read_bytes(), saved)
            # The next rest sample includes the end of the last contact.
            with patch("nelloz_flow.signal.unix_ms", return_value=device.data[-1][2]):
                sid = recognizer.arm("owner", "letters", False, False)["id"]
            self.assertEqual(tap(0, 30)["events"], ["."])
            self.assertEqual(tap(5, 31)["events"], ["-"])

    def test_practice_reuses_sentence_and_advances_one_word(self):
        with TemporaryDirectory() as folder:
            flow = Flow(Path(folder), FixtureBand())
            first = flow.store.new_session("owner", "morse-de-sentences", "train")
            self.assertEqual(flow.store.new_session("owner", "morse-de-sentences", "train"), first)
            sentence = {"word": "das", "word_index": 0, "words": ["das", "ist"]}
            groups = morse.describe_task(sentence, "fast")["groups"]
            self.assertEqual([p["label"] for p in groups[:-1]], list("DAS"))
            self.assertEqual(groups[-1]["label"], "Leerzeichen")
            second = flow.store.advance_morse(first["session"], "owner", first["position"], "de")
            self.assertEqual(second["position"], 1)
            self.assertEqual(second["recorded"], 1)
            self.assertEqual(flow.store.advance_morse(first["session"], "owner", first["position"], "de"), second)
            alphabet = flow.store.new_session("owner", "morse-de-alphabet", "train")
            self.assertEqual(len(morse.describe_task(alphabet, "fast")["groups"]), 1)
            self.assertEqual(flow.store.summary()["train"], 0)
