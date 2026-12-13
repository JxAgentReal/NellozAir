import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from studio import save_json
from studio_beat import BATCH_SIZE, BeatTraining, LEGACY_ROUND_COUNT, ROUND_COUNT, noise_reference, tap_window
import studio_model as model


class FixtureCapture:
    cues = ()

    def snapshot(self):
        return []

    def slice(self, _frames, start, count):
        rng = random.Random(start)
        samples = []
        for i in range(count):
            at = start + i * 1000 / model.BAND_HZ
            row = [32768 + rng.randint(-14, 14) for _ in range(8)]
            for cue in self.cues:
                age = at - cue["ms"]
                label = cue["label"]
                if label != "rest" and not cue.get("silent") and 0 <= age < 75:
                    finger = model.LABELS.index(label) - 1
                    for ch in (finger, finger + 4):
                        row[ch] += round(1550 * math.sin(i * 1.94) * math.sin(math.pi * age / 75))
            samples.append(row)
        return samples


class BeatTests(unittest.TestCase):
    def test_single_gesture_block_and_discarded_round(self):
        capture = FixtureCapture()
        origin = 1700000001000
        token = "a" * 32
        cues = [{"label": "index", "ms": origin + i * 667} for i in range(LEGACY_ROUND_COUNT)]
        proposal = {"round": token, "phrase": "b" * 32, "role": "train", "mode": "single-gesture",
                    "period_ms": 667, "cues": cues}
        with TemporaryDirectory() as test_dir:
            path = Path(test_dir)
            store = BeatTraining(path, capture, save_json)
            mixed = [*cues[:-1], {**cues[-1], "label": "middle"}]
            with self.assertRaisesRegex(ValueError, "eine Geste"):
                store.record({**proposal, "cues": mixed})
            capture.cues = cues
            with patch("studio_beat.time", return_value=(cues[-1]["ms"] + 600) / 1000):
                result = store.record(proposal)
                self.assertEqual(result["counts"]["index"], LEGACY_ROUND_COUNT)
                self.assertEqual(sum(result["counts"].values()), LEGACY_ROUND_COUNT)
                self.assertFalse(result["complete"])
                (path / (token + ".partial.json")).replace(path / (token + ".discarded.json"))
                with self.assertRaisesRegex(ValueError, "zurückgesetzt"):
                    store.record(proposal)
            self.assertNotIn("counts", store.progress(token))

    def test_eighty_taps_in_batches_and_resume_old_partial(self):
        class ShortBufferCapture(FixtureCapture):
            def slice(self, frames, start, count):
                if self.cues[0]["ms"] - start > 1000 and self.cues[0]["ms"] >= 1700000019000:
                    raise ValueError("The quiet lead-in is no longer buffered.")
                return super().slice(frames, start, count)

        capture = ShortBufferCapture()
        token = "c" * 32
        with TemporaryDirectory() as test_dir:
            path = Path(test_dir)
            store = BeatTraining(path, capture, save_json)
            def send(start, count, phrase, mode, period=667):
                cues = [{"label": "index", "ms": start + i * period} for i in range(count)]
                capture.cues = cues
                cmd = {"round": token, "phrase": f"{phrase:032x}", "role": "train", "mode": mode,
                       "period_ms": period, "cues": cues, "block": "d" * 32}
                with patch("studio_beat.time", return_value=(cues[-1]["ms"] + 600) / 1000):
                    return store.record(cmd)
            base = 1700000000000
            self.assertEqual(send(base, 4, 1, "single-gesture")["counts"]["index"], 4)
            first = base + 10000
            for offset in range(0, ROUND_COUNT - 4, BATCH_SIZE):
                size = min(BATCH_SIZE, ROUND_COUNT - 4 - offset)
                result = send(first + offset * 667, size, offset + 2, "continuous-gesture")
            self.assertEqual(result["counts"]["index"], 80)
            self.assertEqual(result["goal"], 80)
            self.assertFalse(result["complete"])

    def test_quality_checks_and_alignment(self):
        capture = FixtureCapture()
        quiet = capture.slice([], 1700000000000, 680)
        reference = noise_reference(quiet)
        self.assertEqual(tap_window(quiet, reference, "index"), (None, "Kein deutlicher Tipp"))
        self.assertEqual(tap_window([[0] * 8] * 680, reference, "rest"), (None, "Signal übersteuert"))
        origin = 1700000001000
        capture.cues = [{"label": "index", "ms": origin + 140}]
        signal = capture.slice([], origin, 680)
        aligned, message = tap_window(signal, reference, "index")
        self.assertEqual(message, "Erfasst")
        self.assertLess(aligned, 140 * model.BAND_HZ / 1000)
        self.assertEqual(tap_window(signal, reference, "rest")[1], "Bewegung in der Ruhe")

    def test_capture_retry_provisional_and_validated_models(self):
        capture = FixtureCapture()
        with TemporaryDirectory() as test_dir:
            path = Path(test_dir)
            store = BeatTraining(path, capture, save_json)
            block_number = 0
            for role in ("train", "train", "train", "validation", "test"):
                block_number += 1
                round_id = f"{block_number:032x}"
                for phrase in range(LEGACY_ROUND_COUNT // 2):
                    begin = 1700000000000 + block_number * 100000 + phrase * 9000
                    period = (667, 500, 400, 333)[phrase % 4]
                    cues = [{"label": label, "ms": begin + index * period}
                            for index, label in enumerate(model.LABELS * 2)]
                    capture.cues = cues
                    command = {"round": round_id, "phrase": f"{phrase + 1:032x}",
                               "role": role, "period_ms": period, "cues": cues}
                    with patch("studio_beat.time", return_value=(cues[-1]["ms"] + 500) / 1000):
                        result = store.record(command)
                        repeat = store.record(command)
                    self.assertEqual(result, repeat)
                    self.assertEqual(set(result["counts"].values()), {(phrase + 1) * 2})
                self.assertTrue(result["complete"])
                if block_number == 1:
                    first = model.load_model(store.read(path / "provisional-model.json"))
                    self.assertTrue(first["provisional"])
                    self.assertEqual(first["profile"]["source"], model.BAND_TAP_PROFILE)
                    self.assertEqual(len(first["mean"]), 48)
                if role in ("validation", "test"):
                    self.assertGreater(result["report"]["accuracy"], .80)
            restored = BeatTraining(path, capture, save_json).progress()
            self.assertEqual(restored["model"], "validated")
            self.assertEqual(restored["training_blocks"], 3)
