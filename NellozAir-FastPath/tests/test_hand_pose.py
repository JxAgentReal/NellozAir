import unittest

from nelloz.hand_pose import HandCommands


class HandCommandsTest(unittest.TestCase):
    def setUp(self):
        self.actions = []
        self.state = HandCommands(self.actions.append)

    def hold(self, pose, start, duration, **context):
        self.state.feed({pose}, start, **context)
        self.state.feed({pose}, start + duration, **context)
        self.state.feed(set(), start + duration + .01, **context)

    def test_select_and_cut_need_a_deliberate_hold(self):
        self.hold("point", 1, .2)
        self.hold("peace", 2, .3)
        self.hold("point", 3, .46, pointer_moving=True)
        self.assertEqual(self.actions, [])
        self.hold("point", 4, .36)
        self.hold("peace", 5, .47)
        self.assertEqual(self.actions, ["select", "cut"])

    def test_screenshot_requires_all_three_counting_poses_in_order(self):
        self.hold("three", 1, .20)
        self.hold("one", 2, .20)
        self.hold("three", 2.4, .20)
        self.assertFalse(self.actions)
        for i, pose in enumerate(("one", "two", "three")):
            self.hold(pose, 4 + i * .35, .22)
        self.assertEqual(self.actions, ["screenshot"])

    def test_tap_prefix_waits_without_firing_fullscreen_or_window_switch(self):
        self.state.tap("little", 1)
        self.state.tick(1.3)
        self.assertFalse(self.actions)
        self.state.tap("ring", 1.35)
        self.state.tick(1.8)
        self.assertFalse(self.actions)
        self.state.tick(1.92)
        self.assertEqual(self.actions, ["window-next"])
        self.state.tap("little", 3)
        self.state.tick(3.6)
        self.assertEqual(self.actions, ["window-next", "fullscreen"])

    def test_five_tap_sequence_takes_precedence_over_shorter_prefixes(self):
        for i, finger in enumerate(("little", "ring", "middle", "index", "little")):
            self.state.tap(finger, 1 + .21 * i)
        self.state.tick(3)
        self.assertEqual(self.actions, ["desktop"])

    def test_only_all_four_held_contacts_close_once(self):
        all_fingers = {"little", "ring", "middle", "index"}
        self.state.chord(all_fingers - {"little"}, 1)
        self.state.chord(all_fingers - {"little"}, 2)
        self.state.chord(all_fingers, 3)
        self.state.chord(all_fingers, 3.4)
        self.assertFalse(self.actions)
        self.state.chord(all_fingers, 3.6)
        self.state.chord(all_fingers, 5)
        self.assertEqual(self.actions, ["window-close"])

    def test_zoom_uses_palm_up_and_snap_and_wiggle_are_separate(self):
        self.hold("curl-flow", 1, .2)
        self.hold("extend-flow", 2, .18, palm_up=True)
        self.hold("curl-flow", 3, .18, palm_up=True)
        self.hold("middle-snap", 4, .01, held_fingers={"index"})
        self.hold("middle-snap", 5, .01)
        self.hold("wiggle", 6, .18)
        self.assertEqual(self.actions, ["zoom-out", "zoom-in", "undo", "app-next"])

    def test_grip_enables_relative_volume_steps_only_while_held(self):
        from math import cos, radians, sin

        def q(deg):
            return (cos(radians(deg) / 2), 0, sin(radians(deg) / 2), 0)

        self.state.motion(q(0), 1)
        self.state.feed({"grip"}, 1)
        self.state.motion(q(30), 1.3)
        self.assertFalse(self.actions)
        self.state.feed({"grip"}, 1.5)
        self.state.motion(q(5), 1.65)
        self.state.motion(q(35), 1.85)
        self.state.feed(set(), 2)
        self.state.motion(q(0), 2.5)
        self.assertEqual(self.actions, ["volume-up", "volume-down"])
