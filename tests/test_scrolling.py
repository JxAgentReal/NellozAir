import math
import unittest

from nelloz.controls import Contacts, Pointer
from nelloz.pointer_profile import PointerProfile


class ScrollTest(unittest.TestCase):
    def setUp(self):
        self.clicks = []
        self.wheel = []
        self.contacts = Contacts(self, Pointer(self))

    def move(self, dx, dy):
        pass

    def button(self, side, down):
        pass

    def click(self, side):
        self.clicks.append(side)

    def scroll(self, steps):
        self.wheel.append(steps)

    def motion(self, now, up=0, sideways=0, *, stamp=None):
        p, z = (math.radians(angle) / 2 for angle in (up, sideways))
        cp, sp, cz, sz = math.cos(p), math.sin(p), math.cos(z), math.sin(z)
        self.contacts.motion({"type": "orientation", "at": round((now if stamp is None else stamp) * 1e6),
                              "values": [cz * cp, cz * sp, sz * sp, sz * cp]}, now)

    def gesture(self, finger, now, action="unknown", derived="unknown"):
        self.contacts.gesture({"finger": finger, "action": action, "derived": derived}, now)

    def grip(self, first="index", second="middle"):
        self.motion(0)
        self.gesture(first, .01, "down", "buttonPress")
        self.gesture(second, .02, "down", "buttonPress")

    def release(self, now):
        self.gesture("index", now, "partialRelease", "buttonRelease")
        self.gesture("middle", now + .005, "partialRelease", "buttonRelease")

    def test_strong_up_stroke_scrolls_before_120ms_release(self):
        self.grip()
        self.motion(.045, 1.6)
        self.motion(.072, 3.8)
        self.motion(.093, 4.6)
        self.assertEqual(self.wheel, [1])
        self.release(.108)
        self.assertEqual(self.clicks, [])

    def test_subtle_down_stroke_scrolls_before_200ms(self):
        self.grip("middle", "index")
        self.motion(.080, -1.3)
        self.motion(.128, -1.7)
        self.assertEqual(self.wheel, [])
        self.motion(.176, -1.7)
        self.assertEqual(self.wheel, [-1])
        self.release(.188)
        self.assertEqual(self.clicks, [])

    def test_short_accidental_three_finger_contact_still_clicks(self):
        self.grip()
        self.motion(.071, 2.0)
        self.motion(.114, 3.0)
        self.release(.132)
        self.assertEqual(self.wheel, [])
        self.assertEqual(self.clicks, ["left"])

    def test_one_vertical_spike_cannot_claim_scroll(self):
        self.grip()
        self.motion(.085, 5)
        self.motion(.106)
        self.release(.119)
        self.assertEqual(self.wheel, [])
        self.assertEqual(self.clicks, ["left"])

    def test_duplicate_orientation_frame_cannot_confirm_scroll(self):
        self.grip()
        self.motion(.085, 5)
        self.motion(.113, 5, stamp=.085)
        self.release(.126)
        self.assertEqual(self.wheel, [])
        self.assertEqual(self.clicks, ["left"])

    def test_partial_release_of_either_finger_stops_a_claimed_scroll(self):
        for finger in ("index", "middle"):
            with self.subTest(finger=finger):
                self.setUp()
                self.grip()
                self.motion(.045, 2)
                self.motion(.089, 5)
                self.assertEqual(self.wheel, [1])
                self.gesture(finger, .105, "partialRelease")
                self.motion(.130, 7)
                self.motion(.168, 11)
                self.release(.181)
                self.assertEqual(self.wheel, [1])
                self.assertEqual(self.clicks, [])

    def test_partial_press_or_direction_event_alone_never_claims_scroll(self):
        self.motion(0)
        self.gesture("index", .01, derived="buttonPress")
        self.gesture("middle", .02, "partialPress", "buttonDown")
        self.motion(.08, 3)
        self.motion(.16, 5)
        self.motion(.22, 6)
        self.release(.24)
        self.assertEqual(self.wheel, [])

    def test_quick_middle_terminal_tap_cannot_leave_scroll_armed(self):
        self.motion(0)
        self.gesture("middle", .01, derived="buttonPress")
        self.gesture("middle", .065, derived="singleTap")
        self.assertFalse(self.contacts.middle_pressed)
        self.gesture("index", .075, derived="buttonPress")
        self.motion(.115, 2)
        self.motion(.150, 5)
        self.release(.162)
        self.assertEqual(self.wheel, [])

    def test_scroll_uses_calibrated_axis_when_wrist_movement_is_oblique(self):
        self.contacts.pointer.profile = PointerProfile(down=(-.6, -.8))
        self.grip()
        self.motion(.045, -1.6, -1.2)
        self.motion(.092, -4.0, -3.0)
        self.assertEqual(self.wheel, [-1])
        self.release(.107)
        self.assertEqual(self.clicks, [])

    def test_vertical_thumb_swipes_send_one_wheel_step_per_swipe(self):
        self.gesture("thumb", .1, action="up")
        self.gesture("thumb", .13, derived="buttonUp")
        self.gesture("thumb", .24, derived="buttonDown")
        self.gesture("thumb", .28, action="down")
        self.gesture("thumb", .42, action="right")
        self.assertEqual(self.wheel, [-1, 1])
        self.assertEqual(self.clicks, [])


if __name__ == "__main__":
    unittest.main()
