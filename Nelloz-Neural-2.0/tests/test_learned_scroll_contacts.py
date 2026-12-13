import math
import unittest

from nelloz.controls import Contacts, Pointer


class LearnedScrollTest(unittest.TestCase):
    def setUp(self):
        self.operations = []
        self.contacts = Contacts(self, Pointer(self), learned_scroll=True)

    def click(self, side):
        self.operations.append(("click", side))

    def button(self, side, down):
        self.operations.append(("button", side, down))

    def move(self, dx, dy):
        self.operations.append(("move", dx, dy))

    def scroll(self, steps):
        self.operations.append(("wheel", steps))

    def enter(self):
        self.operations.append(("enter",))

    def motion(self, now, up=0, sideways=0, *, track_only=False):
        p, z = (math.radians(angle) / 2 for angle in (up, sideways))
        cp, sp, cz, sz = math.cos(p), math.sin(p), math.cos(z), math.sin(z)
        self.contacts.motion({"type": "orientation", "at": round(now * 1e6),
                              "values": [cz * cp, cz * sp, sz * sp, sz * cp]}, now,
                             track_only=track_only)

    def gesture(self, finger, now, action, *, synthetic=False):
        self.contacts.gesture({"finger": finger, "action": action, "synthetic": synthetic}, now)

    def index_pinch(self, start=0):
        self.motion(start)
        self.gesture("index", start + .01, "press")

    def diagnosed_stroke(self, confirm=True):
        self.index_pinch()
        self.motion(.053, 3.2, 2.4)
        self.motion(.102, 7.1, 5.3)
        self.assertEqual(self.operations, [])
        if confirm:
            self.contacts.set_scroll_grip(True, .11)
        self.motion(.137, 10.1, 7.6)
        self.motion(.173, 13.8, 10.4)

    def test_learned_grip_scrolls_with_index_events_only_and_oblique_motion(self):
        self.diagnosed_stroke()
        self.assertFalse(self.contacts.middle_pressed)
        self.assertEqual(self.operations, [("wheel", 1)])
        self.gesture("index", .18, "release")
        self.assertIsNone(self.contacts.scroll_started)
        self.assertEqual(self.operations, [("wheel", 1)])

    def test_missing_confirmation_allows_ordinary_drag_after_guard(self):
        self.diagnosed_stroke(confirm=False)
        self.assertEqual(self.operations, [])
        self.motion(.22, 14.5, 12.5)
        self.assertTrue(self.contacts.drag)
        self.contacts.set_scroll_grip(True, .23)
        self.motion(.26, 17.5, 13.5)
        self.assertEqual(self.operations[0], ("button", "left", True))
        self.assertFalse(any(op[0] == "wheel" for op in self.operations))

    def test_no_profile_does_not_delay_drag_or_arm_learned_scroll(self):
        self.contacts = Contacts(self, Pointer(self))
        self.index_pinch()
        self.motion(.045)
        self.contacts.set_scroll_grip(True, .051)
        self.motion(.10, 5)
        self.assertTrue(self.contacts.drag)
        self.assertFalse(any(op[0] == "wheel" for op in self.operations))

    def test_confirmation_does_not_latch_before_a_trusted_index_press(self):
        self.motion(0)
        self.gesture("index", .01, "press", synthetic=True)
        self.contacts.set_scroll_grip(True, .02)
        self.assertIsNone(self.contacts.pressed_at)
        self.gesture("index", .038, "press")
        self.motion(.10, 5)
        self.motion(.15, 8)
        self.assertEqual(self.operations, [])

    def test_early_classifier_loss_keeps_a_normal_short_click(self):
        self.index_pinch()
        self.contacts.set_scroll_grip(True, .025)
        self.motion(.058, 2)
        self.contacts.set_scroll_grip(False, .067)
        self.motion(.095, 3)
        self.gesture("index", .12, "release")
        self.assertEqual(self.operations, [("click", "left")])

    def test_loss_of_active_learned_grip_never_rearms_or_clicks_on_release(self):
        self.diagnosed_stroke()
        self.contacts.set_scroll_grip(False, .18)
        self.assertIsNone(self.contacts.scroll_started)
        self.contacts.set_scroll_grip(True, .19)
        self.motion(.20, 13.8, 10.4)
        self.gesture("index", .22, "release")
        self.assertEqual(self.operations, [("wheel", 1)])

    def test_unmatched_real_middle_release_overrides_active_learned_grip(self):
        self.diagnosed_stroke()
        self.gesture("middle", .18, "release")
        self.contacts.set_scroll_grip(True, .19)
        self.assertIsNone(self.contacts.scroll_started)
        self.motion(.23, 12, 10.1)
        self.gesture("index", .25, "release")
        self.assertEqual(self.operations, [("wheel", 1)])

    def test_unmatched_middle_release_blocks_late_classifier_confirmation(self):
        self.index_pinch()
        self.gesture("middle", .05, "release")
        self.contacts.set_scroll_grip(True, .06)
        self.motion(.10, 2.5)
        self.motion(.14, 3.0)
        self.assertIsNone(self.contacts.scroll_candidate)
        self.assertFalse(any(op[0] == "wheel" for op in self.operations))

    def test_normal_firmware_chord_keeps_stricter_direction_ratio(self):
        self.index_pinch()
        self.gesture("middle", .02, "press")
        self.motion(.08, 5, 4)
        self.motion(.18, 8, 6)
        self.motion(.22, 13.8, 10.4)
        self.assertFalse(any(op[0] == "wheel" for op in self.operations))

    def test_tracking_only_never_outputs_wheel_and_clear_forgets_grip(self):
        self.index_pinch()
        self.contacts.set_scroll_grip(True, .025)
        self.motion(.09, 8, track_only=True)
        self.motion(.17, 12, track_only=True)
        self.contacts.clear()
        self.motion(.23, 13.8, 10.4)
        self.assertIsNone(self.contacts.scroll_candidate)
        self.assertEqual(self.operations, [])

    def test_isolated_middle_pinch_still_sends_enter(self):
        self.motion(0)
        self.gesture("middle", .01, "press")
        for frame in range(1, 26):
            now = .01 + .05 * frame
            self.contacts.set_scroll_grip(True, now)
            self.motion(now)
            self.contacts.tick(now)
        self.gesture("middle", 1.28, "release")
        self.assertEqual(self.operations, [("enter",)])

    def test_context_hold_still_opens_menu(self):
        self.index_pinch()
        for frame in range(1, 15):
            now = .01 + .05 * frame
            self.motion(now)
            self.contacts.tick(now)
        self.gesture("index", .73, "release")
        self.assertEqual(self.operations, [("click", "right")])


if __name__ == "__main__":
    unittest.main()
