import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nelloz.scroll_profile import POSES, REPETITIONS, ScrollCalibration, ScrollGrip, ScrollProfile, load_scroll_profile


AMPLITUDE = {
    "rest": (3, 5, 3, 7, 9, 6, 3, 5),
    "index": (24, 33, 39, 15, 11, 6, 8, 11),
    "index_reverse": (18, 19, 26, 19, 14, 8, 12, 8),
    "middle": (6, 17, 15, 32, 38, 12, 16, 11),
    "triple": (33, 38, 42, 38, 42, 22, 23, 12),
}


def examples():
    return {pose: [[tuple(math.log1p(level * 2) + noise for level in AMPLITUDE[
        "index_reverse" if pose == "index" and repetition == 1 else pose])
        for noise in (-.03, .03, -.02, .02) * 3] for repetition in range(REPETITIONS)] for pose in POSES}


def event(pose, sequence):
    return {"type": "emg", "sequence": sequence,
            "values": [32768 + (-1) ** sample * level
                       for sample in range(16) for level in AMPLITUDE[pose]]}


class ScrollProfileTest(unittest.TestCase):
    def test_only_a_distinct_triple_is_recognized_and_round_trips(self):
        samples = examples()
        profile = ScrollProfile.fit(samples)
        loaded = ScrollProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
        for pose in POSES:
            self.assertEqual(loaded.indicates_triple(samples[pose][0][0]), pose == "triple")
        self.assertFalse(loaded.indicates_triple(samples["index"][1][0]))
        self.assertFalse(loaded.indicates_triple((0,) * 8))

    def test_rejects_triple_which_duplicates_index(self):
        samples = examples()
        samples["triple"] = samples["index"]
        with self.assertRaisesRegex(ValueError, "nicht sicher"):
            ScrollProfile.fit(samples)

    def test_rejects_a_false_positive_in_a_held_out_single_grip(self):
        samples = examples()
        samples["middle"][1][0] = samples["triple"][1][0]
        with self.assertRaisesRegex(ValueError, "nicht sicher"):
            ScrollProfile.fit(samples)

    def test_requires_independent_repeats_and_rejects_bad_json(self):
        with self.assertRaisesRegex(ValueError, "zwei vollständige"):
            ScrollProfile.fit({pose: blocks[:1] for pose, blocks in examples().items()})
        bad = ScrollProfile.fit(examples()).to_dict()
        bad["scales"] = (0,) * 8
        with self.assertRaisesRegex(ValueError, "ungültig"):
            ScrollProfile.from_dict(bad)


class ScrollGripTest(unittest.TestCase):
    def setUp(self):
        self.grip = ScrollGrip(ScrollProfile.fit(examples()))
        self.clock = 0
        self.sequence = 0

    def batches(self, pose, count):
        for _ in range(count):
            active = self.grip.feed(event(pose, self.sequence), self.clock)
            self.clock += 1 / 128
            self.sequence += 1
        return active

    def test_needs_two_windows_and_stops_on_single_pinch(self):
        self.assertFalse(self.batches("index_reverse", 32))
        self.assertFalse(self.batches("triple", 8))
        self.assertTrue(self.batches("triple", 8))
        self.assertFalse(self.batches("middle", 8))

    def test_stream_gap_or_stale_signal_clears_grip(self):
        self.assertTrue(self.batches("triple", 16))
        self.sequence += 1
        self.assertFalse(self.batches("triple", 1))
        self.assertTrue(self.batches("triple", 15))
        self.assertFalse(self.grip.tick(self.clock + .19))
        self.assertFalse(self.grip.active)


class ScrollCalibrationTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "scrollprofil.json"
        self.messages = []
        self.profiles = []
        self.calibration = ScrollCalibration(self.path, self.messages.append, self.profiles.append)

    def capture(self, pose, at, frames=140):
        self.assertTrue(self.calibration.capture(at))
        for sequence in range(frames):
            self.calibration.feed(event(pose, sequence), at + .36 + sequence / 128)
        self.calibration.tick(at + 1.52)

    def test_complete_repetitions_save_model_features_only(self):
        self.assertIsNone(load_scroll_profile(self.path))
        self.assertTrue(self.calibration.start(0))
        self.assertFalse(self.calibration.start(.01))
        for repetition in range(REPETITIONS):
            for step, pose in enumerate(POSES):
                grip = "index_reverse" if pose == "index" and repetition == 1 else pose
                self.capture(grip, 2 + 3 * (repetition * len(POSES) + step))
        self.assertFalse(self.calibration.active)
        self.assertEqual(len(self.profiles), 1)
        self.assertEqual(load_scroll_profile(self.path), self.profiles[0])
        saved = json.loads(self.path.read_text(encoding="utf-8"))
        self.assertEqual(set(saved), {"version", "scales", "centers"})
        self.assertEqual(len(saved["centers"]["triple"]), REPETITIONS)

    def test_short_capture_reprompts_and_timeout_preserves_existing_file(self):
        self.path.write_text("vorhandenes Profil", encoding="utf-8")
        self.calibration.start(0)
        self.capture("rest", 1, frames=10)
        self.assertTrue(self.calibration.active)
        self.assertIn("Zu wenige Muskelsignale", self.messages[-1])
        self.calibration.tick(3 + ScrollCalibration.CONFIRM_TIMEOUT)
        self.assertFalse(self.calibration.active)
        self.assertIn("abgelaufen", self.messages[-1])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "vorhandenes Profil")
