import math
import unittest

from nelloz.movement_mode import A, D, S, W, MovementMode


def orientation(pitch, roll, now):
    p, r = math.radians(pitch) / 2, -math.radians(roll) / 2
    cp, sp, cr, sr = math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    return {"type": "orientation", "at": round(now * 1e6),
            "values": [cp * cr, sp * cr, cp * sr, sp * sr]}


class MovementTests(unittest.TestCase):
    def setUp(self):
        self.operations = []
        self.notices = []
        self.mode = MovementMode(self.send_key, self.notices.append)
        self.now = 0.0
        self.foreground = 4321

    def send_key(self, key, down):
        self.operations.append((key, down))

    def frames(self, pitch, roll, count=10, **options):
        for _ in range(count):
            self.now += .015
            self.mode.feed(orientation(pitch, roll, self.now), self.now, self.foreground,
                           **options)

    def enter(self, pitch=0, roll=0):
        self.assertTrue(self.mode.enter(self.foreground, self.now))
        self.frames(pitch, roll, 28)
        self.assertTrue(self.mode.calibrated)
        self.assertEqual(self.operations, [])

    def test_diagonals_are_held_once_and_released_at_neutral(self):
        self.enter(3, -18)
        self.frames(-15, 2, 60)
        self.assertEqual(self.operations, [(W, True), (D, True)])
        self.frames(3, -18)
        self.assertEqual(self.operations, [(W, True), (D, True), (W, False), (D, False)])

    def test_hysteresis_around_forward_threshold(self):
        self.enter()
        self.frames(-9, 0)
        self.assertEqual(self.operations, [])
        self.frames(-12, 0)
        self.frames(-8, 0)
        self.assertEqual(self.operations, [(W, True)])
        self.frames(-4, 0)
        self.assertEqual(self.operations[-1], (W, False))

    def test_releases_opposing_keys_before_pressing_them(self):
        self.enter()
        self.frames(-20, -23)
        self.frames(20, 23)
        self.assertEqual(self.operations, [(W, True), (A, True), (W, False), (A, False),
                                           (S, True), (D, True)])

    def test_focus_change_releases_keys_and_disarms(self):
        self.enter()
        self.frames(-20, 23)
        self.foreground += 1
        self.mode.tick(self.now, self.foreground)
        self.assertFalse(self.mode.active)
        self.assertEqual(self.operations[-2:], [(W, False), (D, False)])
        self.frames(-20, 23)
        self.assertEqual(len(self.operations), 4)

    def test_invalid_or_duplicate_samples_do_not_keep_keys_held(self):
        self.enter()
        self.frames(-20, -23)
        last_frame = orientation(-20, -23, self.now)
        invalid = orientation(-20, -23, self.now + .15)
        invalid["values"] = [0, 0, 0, 0]
        self.mode.feed(invalid, self.now + .15, self.foreground)
        self.mode.feed(last_frame, self.now + .20, self.foreground)
        self.mode.tick(self.now + .30, self.foreground)
        self.assertFalse(self.mode.active)
        self.assertEqual(self.operations[-2:], [(W, False), (A, False)])

    def test_neutral_requires_a_still_pose(self):
        self.assertTrue(self.mode.enter(self.foreground, self.now))
        for sample in range(10):
            self.frames(6 if sample % 2 else -6, 0, 5)
        self.assertFalse(self.mode.calibrated)
        self.assertEqual(self.operations, [])
        self.frames(0, 0, 28)
        self.assertTrue(self.mode.calibrated)

    def test_neutral_calibration_handles_roll_wrap(self):
        self.assertTrue(self.mode.enter(self.foreground, self.now))
        for sample in range(28):
            self.frames(0, 179 if sample % 2 else -179, 1)
        self.assertTrue(self.mode.calibrated)
        self.frames(0, -160)
        self.assertEqual(self.operations, [(D, True)])

    def test_clear_is_idempotent(self):
        self.enter()
        self.frames(20, 0)
        self.mode.clear()
        self.mode.clear()
        self.assertFalse(self.mode.active)
        self.assertEqual(self.operations, [(S, True), (S, False)])

    def test_denied_release_blocks_opposite_key_until_retry_succeeds(self):
        deny_release = True

        def sometimes_send(key, down):
            if key == W and not down and deny_release:
                return False
            self.send_key(key, down)

        self.mode = MovementMode(sometimes_send)
        self.enter()
        self.frames(-20, 0)
        self.frames(20, 0)
        self.assertEqual(self.operations, [(W, True)])
        deny_release = False
        self.frames(20, 0)
        self.assertEqual(self.operations, [(W, True), (W, False), (S, True)])

    def test_movement_does_not_arm_without_a_foreground_window(self):
        self.assertFalse(self.mode.enter(None, self.now))
        self.assertFalse(self.mode.active)

    def test_configured_axis_inversion(self):
        self.mode = MovementMode(self.send_key, invert_x=True, invert_y=True)
        self.enter()
        self.frames(-20, 23)
        self.assertEqual(self.operations, [(A, True), (S, True)])

    def test_pinch_holds_direction_while_aiming_until_release(self):
        self.enter()
        self.frames(0, 0, armed=False, lock_after=.20)
        self.frames(-20, 23, 24, lock_after=.20)
        self.assertTrue(self.mode.locked)
        self.frames(25, -30, 30, lock_after=.20)
        self.assertEqual(self.operations, [(W, True), (D, True)])
        self.mode.release()
        self.assertFalse(self.mode.locked)
        self.assertTrue(self.mode.calibrated)
        self.assertEqual(self.operations, [(W, True), (D, True), (W, False), (D, False)])
        self.frames(25, -30, 24, armed=False, lock_after=.20)
        self.assertEqual(len(self.operations), 4)

    def test_each_pinch_uses_current_aim_pose_as_its_center(self):
        self.enter()
        self.frames(20, -35, armed=False, lock_after=.20)
        self.frames(20, -35, 24, lock_after=.20)
        self.assertEqual(self.operations, [])
        self.assertFalse(self.mode.locked)
        self.frames(0, -35, 24, lock_after=.20)
        self.assertTrue(self.mode.locked)
        self.assertEqual(self.operations, [(W, True)])

    def test_direction_change_restarts_lock_confirmation(self):
        self.enter()
        self.frames(0, 0, armed=False, lock_after=.20)
        self.frames(-20, 0, 10, lock_after=.20)
        self.assertFalse(self.mode.locked)
        self.frames(20, 0, 12, lock_after=.20)
        self.assertFalse(self.mode.locked)
        self.assertEqual(self.operations, [(W, True), (W, False), (S, True)])
        self.frames(20, 0, 9, lock_after=.20)
        self.assertTrue(self.mode.locked)

    def test_locked_direction_stops_on_invalid_orientation(self):
        self.enter()
        self.frames(-20, 23, 30, lock_after=.20)
        self.assertTrue(self.mode.locked)
        bad = {"type": "orientation", "at": round((self.now + .015) * 1e6),
               "values": [0, 0, 0, 0]}
        self.mode.feed(bad, self.now + .015, self.foreground, lock_after=.20)
        self.assertFalse(self.mode.active)
        self.assertEqual(self.operations[-2:], [(W, False), (D, False)])

    def test_locked_direction_stops_on_stale_input_or_focus_change(self):
        for lose_focus in (False, True):
            with self.subTest(lose_focus=lose_focus):
                self.setUp()
                self.enter()
                self.frames(-20, 23, 30, lock_after=.20)
                self.assertTrue(self.mode.locked)
                if lose_focus:
                    self.mode.tick(self.now, self.foreground + 1)
                else:
                    self.mode.tick(self.now + .30, self.foreground)
                self.assertFalse(self.mode.active)
                self.assertEqual(self.operations[-2:], [(W, False), (D, False)])

    def test_missing_frames_do_not_count_toward_lock_confirmation(self):
        self.enter()
        self.frames(-20, 0, 10, lock_after=.20)
        self.now += .16
        self.frames(-20, 0, 1, lock_after=.20)
        self.assertTrue(self.mode.active)
        self.assertFalse(self.mode.locked)
        self.assertEqual(self.operations, [(W, True)])


if __name__ == "__main__":
    unittest.main()
