from itertools import accumulate
import math
import unittest

from nelloz.controls import Pointer


class Motion:
    def __init__(self):
        self.horizontal = []

    def move(self, dx, dy):
        self.horizontal.append(dx)


def simulate(trajectory, seconds, *, gain=30, gyro=None, pinch_at=None):
    motion = Motion()
    pointer = Pointer(motion, gain)
    last = trajectory(0)
    for frame in range(round(128 * seconds)):
        t = frame / 128
        angle = trajectory(t)
        velocity = (angle - last) * 128
        stamp = int(t * 1e6)
        measured = velocity if gyro is None else gyro(velocity)
        pointer.speed((0, 0, measured / .07), t, stamp=stamp)
        if pinch_at == frame:
            pointer.pinch(t)
        pointer.aim((angle, 0, 0), stamp, t)
        last = angle
    return motion.horizontal


class PrecisionTest(unittest.TestCase):
    def test_equal_angular_motion_gives_equal_cursor_distance(self):
        slow = simulate(lambda t: -min(6 * t, 12), 2.65)
        fast = simulate(lambda t: -min(60 * t, 12), .85)
        self.assertAlmostEqual(sum(slow), sum(fast), delta=1)
        self.assertGreater(sum(fast), 350)

    def test_small_tremor_does_not_move_the_pointer(self):
        motion = simulate(lambda t: .1 * math.sin(40 * t) + .06 * math.sin(59 * t), 3)
        self.assertEqual(sum(map(abs, motion)), 0)

    def test_inconsistent_gyro_does_not_make_pointer_follow_tremor(self):
        samples = simulate(lambda t: .16 * math.sin(40 * t) + .09 * math.sin(59 * t),
                           3, gain=32, gyro=lambda _: 45)
        self.assertLessEqual(max(map(abs, accumulate(samples)), default=0), 2)
        self.assertLess(sum(map(abs, samples)), 42)

    def test_low_gyro_preserves_deliberate_movement_during_pinch(self):
        def move(t):
            return -min(60 * max(t - .3, 0), 12)

        matched = simulate(move, 1, gain=32, pinch_at=39)
        weak = simulate(move, 1, gain=32, pinch_at=39, gyro=lambda rate: rate * .05)
        self.assertGreater(sum(weak), 370)
        self.assertAlmostEqual(sum(weak), sum(matched), delta=3)

    def test_batched_gyro_uses_the_bands_sample_time(self):
        pointer = Pointer(Motion())
        pointer.speed((0, 0, 0), 1.0, stamp=1_000_000)
        pointer.speed((0, 0, 600), 1.0, stamp=1_008_000)
        filtered = pointer.gyro[1]
        self.assertGreater(filtered, 9)
        pointer.speed((0, 0, 6000), 1.0, stamp=1_008_000)
        self.assertEqual(pointer.gyro[1], filtered)
