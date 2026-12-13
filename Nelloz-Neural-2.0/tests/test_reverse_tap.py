import math
import unittest

from nelloz.controls import Contacts, Pointer


class ReverseTapTest(unittest.TestCase):
    def setUp(self):
        self.clicks = []
        self.buttons = []
        self.scrolls = []
        self.contacts = Contacts(self, Pointer(self))

    def click(self, side):
        self.clicks.append(side)

    def button(self, side, down):
        self.buttons.append((side, down))

    def move(self, dx, dy):
        pass

    def scroll(self, steps):
        self.scrolls.append(steps)

    def motion(self, now, *, up=True, elevation=0, roll=None):
        roll = (-142 if up else 0) if roll is None else roll
        r, p = (math.radians(value) / 2 for value in (-roll, elevation))
        cr, sr, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
        self.contacts.motion({"type": "orientation", "at": round(now * 1e6),
                              "values": [cp * cr, sp * cr, cp * sr, sp * sr]}, now)

    def gesture(self, now, action="unknown", derived="unknown", *, synthetic=False, finger="index"):
        self.contacts.gesture({"finger": finger, "action": action, "derived": derived,
                               "synthetic": synthetic}, now)

    def test_terminal_tap_finishes_pinch_without_a_release_edge(self):
        self.motion(0)
        self.gesture(.01, derived="buttonPress")
        self.gesture(.13, derived="singleTap")
        self.gesture(.14, "release")
        self.gesture(.15, "tap")
        self.assertIsNone(self.contacts.pressed_at)
        self.assertEqual(self.clicks, ["right"])

    def test_trusted_tap_recovers_after_synthetic_release_and_roll_back(self):
        self.motion(0)
        self.gesture(.01, "press")
        self.gesture(.10, "release", synthetic=True)
        self.assertEqual(self.clicks, [])
        self.motion(.11, up=False)
        self.gesture(.13, derived="singleTap")
        self.gesture(.15, derived="buttonRelease")
        self.assertEqual(self.clicks, ["right"])

    def test_trusted_release_recovers_after_synthetic_release(self):
        self.motion(0)
        self.gesture(.01, "press")
        self.gesture(.10, "release", synthetic=True)
        self.gesture(.13, derived="buttonRelease")
        self.gesture(.15, derived="singleTap")
        self.assertEqual(self.clicks, ["right"])

    def test_synthetic_gestures_never_click_without_confirmation(self):
        self.motion(0)
        self.gesture(.01, "press")
        self.gesture(.10, "release", synthetic=True)
        self.gesture(.12, derived="singleTap", synthetic=True)
        self.motion(.42, up=False)
        self.gesture(.43, "tap")
        self.assertEqual(self.clicks, ["left"])

    def test_compound_firmware_tap_near_start_is_not_lost(self):
        self.motion(0)
        self.gesture(.01, "release", "singleTap")
        self.gesture(.02, "tap")
        self.assertEqual(self.clicks, ["right"])

    def test_opposite_of_default_down_is_reverse_but_intermediate_roll_is_left(self):
        self.motion(0, roll=168)
        self.gesture(.01, "tap")
        self.motion(.26, roll=100)
        self.gesture(.27, "tap")
        self.assertEqual(self.clicks, ["right", "left"])

    def test_reverse_tap_after_drag_survives_previous_contact_deduplication(self):
        self.motion(0, up=False)
        self.gesture(.01, "press")
        self.motion(.055, up=False)
        self.motion(.105, up=False, elevation=6)
        self.gesture(.117, "release")
        self.assertEqual(self.buttons, [("left", True), ("left", False)])
        self.gesture(.119, derived="singleTap")
        self.motion(.145, roll=168)
        self.gesture(.192, derived="singleTap")
        self.gesture(.196, "tap")
        self.assertEqual(self.clicks, ["right"])

    def test_stationary_reverse_hold_opens_one_native_menu(self):
        self.motion(0)
        self.gesture(.01, "press")
        for frame in range(1, 41):
            now = .01 + frame * .02
            self.motion(now)
            self.contacts.tick(now)
        self.gesture(.82, derived="buttonHoldRelease")
        self.gesture(.83, derived="singleTap")
        self.assertEqual(self.clicks, ["right"])

    def test_derived_hold_and_release_without_raw_edges_open_once(self):
        self.motion(0, up=False)
        self.gesture(.01, derived="buttonHold")
        self.motion(.17, up=False)
        self.gesture(.18, derived="buttonHoldRelease")
        self.gesture(.19, derived="singleTap")
        self.assertEqual(self.clicks, ["right"])

    def test_scroll_terminal_tap_never_opens_context_menu(self):
        self.motion(0)
        self.gesture(.01, "press")
        self.gesture(.02, "press", finger="middle")
        for frame in range(1, 14):
            self.motion(.02 + frame * .02, elevation=frame)
        self.gesture(.30, derived="singleTap")
        self.gesture(.31, "release", finger="middle")
        self.assertTrue(self.scrolls)
        self.assertIsNone(self.contacts.pressed_at)
        self.assertEqual(self.clicks, [])


if __name__ == "__main__":
    unittest.main()
