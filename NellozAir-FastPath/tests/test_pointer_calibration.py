import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from nelloz.calibration import PointerCalibration, load_pointer_profile
from nelloz.pointer_profile import PointerProfile


def orientation(turn, tilt):
    yaw, pitch = (math.radians(angle) / 2 for angle in (turn, tilt))
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return {"type": "orientation", "values": (cy * cp, cy * sp, sy * sp, sy * cp)}


class PointerCalibrationTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name) / "zeigerprofil.json"
        self.messages = []
        self.profiles = []
        self.session = PointerCalibration(self.path, self.messages.append, self.profiles.append)

    def capture(self, now, turn, tilt, *, frames=24, wobble=0):
        self.assertTrue(self.session.capture(now))
        self.assertFalse(self.session.capture(now + .01))
        for frame in range(frames):
            elapsed = (frame + 1) * .68 / (frames + 1)
            noise = wobble * (-1) ** frame
            self.session.motion(orientation(83, 80), now + .13)
            self.session.motion({"type": "gyro"}, now + .31)
            self.session.motion(orientation(turn + noise, tilt), now + .30 + elapsed)
            self.session.motion(orientation(-85, -80), now + 1.01)
        self.session.tick(now + 1.02)

    def complete(self):
        self.capture(1, 0, 0)
        self.capture(3, 16, 0)
        self.capture(5, -2, 1)
        self.capture(7, -2, -15)

    def test_explicit_capture_of_four_poses_persists_and_applies_once(self):
        self.assertTrue(self.session.start(0))
        self.assertFalse(self.session.start(.01))
        self.session.motion(orientation(0, 0), .20)
        self.session.tick(.25)
        self.assertEqual(len(self.messages), 1)
        self.capture(1, 0, 0)
        self.assertFalse(self.path.exists())
        self.capture(3, 16, 0)
        self.capture(5, -2, 1)
        self.capture(7, -2, -15)

        self.assertFalse(self.session.active)
        self.assertEqual(len(self.profiles), 1)
        self.assertEqual(load_pointer_profile(self.path), self.profiles[0])
        x, y = self.profiles[0].map_steps(3, -2)
        self.assertAlmostEqual(x, 3)
        self.assertAlmostEqual(y, 2)
        self.assertIn("gespeichert", self.messages[-1])

    def test_insufficient_or_unstable_capture_repeats_current_pose(self):
        self.session.start(0)
        self.capture(1, 0, 0, frames=5)
        self.assertIn("Zu wenige Banddaten", self.messages[-1])
        self.assertIn("bequem nach vorn", self.messages[-1])
        self.capture(3, 0, 0, wobble=5)
        self.assertIn("Wiederhole diese Position", self.messages[-1])
        self.assertTrue(self.session.active)
        self.capture(5, 0, 0)
        self.assertIn("nach rechts", self.messages[-1])

    def test_short_right_and_collinear_down_can_be_recaptured(self):
        self.session.start(0)
        self.capture(1, 0, 0)
        self.capture(3, 2, 0)
        self.assertIn("Wiederhole diese Position", self.messages[-1])
        self.capture(5, 16, 0)
        self.capture(7, 0, 0)
        self.capture(9, -15, 2)
        self.assertIn("Linie", self.messages[-1])
        self.assertIn("nach unten", self.messages[-1])
        self.capture(11, 0, -16)
        self.assertEqual(len(self.profiles), 1)

    def test_cancel_or_missing_confirmation_preserves_old_profile(self):
        self.path.write_text("vorhandenes Profil", encoding="utf-8")
        self.session.start(0)
        self.capture(1, 0, 0)
        self.session.cancel()
        self.assertFalse(self.session.active)
        self.assertIn("abgebrochen", self.messages[-1])
        self.session.start(3)
        self.session.tick(3 + PointerCalibration.CONFIRM_TIMEOUT)
        self.assertFalse(self.session.active)
        self.assertIn("abgelaufen", self.messages[-1])
        self.assertEqual(self.path.read_text(encoding="utf-8"), "vorhandenes Profil")
        self.assertFalse(self.profiles)

    def test_save_failure_preserves_old_profile_and_resumes(self):
        import json

        stock = PointerProfile()
        self.path.write_text(json.dumps(stock.to_dict()), encoding="utf-8")
        self.session.start(0)
        with patch.object(Path, "replace", side_effect=PermissionError("gesperrt")):
            self.complete()
        self.assertEqual(load_pointer_profile(self.path), stock)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        self.assertFalse(self.profiles)
        self.assertFalse(self.session.active)
        self.assertIn("nicht gespeichert", self.messages[-1])
