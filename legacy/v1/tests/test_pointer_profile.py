import json
import math
import unittest

from nelloz.pointer_profile import PointerProfile, fit_pointer_profile


def stationary(azimuth, elevation):
    return [(math.remainder(azimuth + noise, 360), elevation - noise, None)
            for noise in (-.12, -.04, 0, .04, .12) * 5]


class PointerProfileTest(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected):
        for value, reference in zip(actual, expected, strict=True):
            self.assertAlmostEqual(value, reference, places=6)

    def test_default_preserves_raw_signs(self):
        self.assertVectorAlmostEqual(PointerProfile().map_steps(-2.2, 1.5), (2.2, -1.5))

    def test_oblique_axes_cancel_crosstalk_at_equal_gain(self):
        origin = 80, 5
        right_direction = .8, -.6
        down_direction = .28, .96
        right = tuple(start + axis * 14 for start, axis in zip(origin, right_direction))
        down = tuple(start + axis * 20 for start, axis in zip(origin, down_direction))
        profile = fit_pointer_profile(stationary(*origin), stationary(*right), stationary(*down))

        self.assertVectorAlmostEqual(profile.map_steps(*right_direction), (1, 0))
        self.assertVectorAlmostEqual(profile.map_steps(*down_direction), (0, 1))
        diagonal = tuple(-4 * right + 3 * down for right, down in zip(right_direction, down_direction))
        self.assertVectorAlmostEqual(profile.map_steps(*diagonal), (-4, 3))

    def test_wrap_and_outlier_do_not_reverse_the_axis(self):
        start = stationary(179.96, 7) + [(12, 12, 97)]
        profile = fit_pointer_profile(start, stationary(-165, 7), stationary(179.96, -8))
        self.assertVectorAlmostEqual(profile.map_steps(3, -2), (3, 2))

    def test_down_can_start_from_its_own_neutral_pose(self):
        profile = fit_pointer_profile(stationary(75, 4), stationary(90, 4), stationary(70, 18),
                                      down_origin=stationary(70, 3))
        self.assertVectorAlmostEqual(profile.map_steps(3, 2), (3, 2))

    def test_profile_round_trips_as_json(self):
        profile = PointerProfile((.8, -.6), (.28, .96))
        loaded = PointerProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
        self.assertVectorAlmostEqual(loaded.map_steps(2, 4), profile.map_steps(2, 4))

    def test_rejects_unstable_or_missing_samples(self):
        start = stationary(80, 2)
        down = stationary(80, -12)
        with self.assertRaisesRegex(ValueError, "Zu wenige.*rechts"):
            fit_pointer_profile(start, [(90, 3)] * 4, down)
        noisy = [(90 + i / 2, 3 + i / 2) for i in range(24)]
        with self.assertRaisesRegex(ValueError, "rechts.*ruhig"):
            fit_pointer_profile(start, noisy, down)

    def test_rejects_small_and_nearly_collinear_directions(self):
        start = stationary(80, 2)
        with self.assertRaisesRegex(ValueError, "15 Grad nach rechts"):
            fit_pointer_profile(start, stationary(83, 4), stationary(80, -12))
        with self.assertRaisesRegex(ValueError, "Linie"):
            fit_pointer_profile(start, stationary(65, 2), stationary(94, 4))

    def test_rejects_calibration_near_vertical_orientation(self):
        with self.assertRaisesRegex(ValueError, "Waagerechten"):
            fit_pointer_profile(stationary(75, 67), stationary(90, 67), stationary(75, 52))

    def test_rejects_malformed_profiles(self):
        for data in ({"version": 2}, {"version": 1, "right": [0, 1]},
                     {"version": 1, "right": [math.nan, 0], "down": [0, -1]},
                     {"version": 1, "right": [10 ** 400, 0], "down": [0, -1]},
                     {"version": 1, "right": [0, -1], "down": [0, -1]}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                PointerProfile.from_dict(data)
