import unittest
from unittest.mock import Mock, call

from nelloz.controls import Contacts, Pointer
from nelloz.input_modes import InputModes
from test_movement_mode import orientation


class InputModesTest(unittest.TestCase):
    def setUp(self):
        self.desktop = Mock(relative_mouse=False, aim_suppressed=False)
        self.desktop.foreground.return_value = 55
        self.desktop.game_key.return_value = True
        self.pointer = Pointer(self.desktop, gain=32)
        self.mode = InputModes(self.desktop, Contacts(self.desktop, self.pointer), Mock(), Mock())

    def test_middle_contact_locks_game_movement_and_restores_aim_until_release(self):
        self.mode.switch("game", 1)
        self.assertTrue(self.desktop.relative_mouse)
        self.assertEqual(self.pointer.gain, 12)
        for offset in range(1, 25):
            now = 1 + .02 * offset
            self.mode.motion(orientation(0, 0, now), now)
        for offset in range(25, 30):
            now = 1 + .02 * offset
            self.mode.motion(orientation(5, 0, now), now)
        self.desktop.game_key.assert_not_called()
        self.mode.gesture({"finger": "middle", "action": "press"}, now)
        self.assertTrue(self.desktop.aim_suppressed)
        for offset in range(30, 50):
            now = 1 + .02 * offset
            self.mode.motion(orientation(-14, 0, now), now)
        self.desktop.game_key.assert_called_once_with(ord("W"), True)
        self.assertTrue(self.mode.movement.locked)
        self.assertFalse(self.desktop.aim_suppressed)
        self.desktop.move.reset_mock()
        for offset in range(50, 60):
            now = 1 + .02 * offset
            self.mode.motion(orientation(-14 + (offset - 49) * 2, 0, now), now)
        self.desktop.move.assert_called()
        self.desktop.game_key.assert_called_once_with(ord("W"), True)
        self.assertTrue(self.mode.game_release({"finger": "middle", "action": "partialRelease"}))
        self.desktop.game_key.assert_called_with(ord("W"), False)
        self.assertFalse(self.mode.movement.locked)
        self.assertFalse(self.desktop.aim_suppressed)
        self.mode.switch("game", now)
        self.assertEqual(self.pointer.gain, 32)
        self.assertFalse(self.desktop.relative_mouse)

    def test_switching_to_keyboard_sends_enter_without_mouse_events(self):
        self.mode.switch("keyboard", 1)
        self.mode.gesture({"type": "gesture", "finger": "index", "action": "tap"}, 1.1)
        self.desktop.key.assert_called_once_with(0x0D, (), None, False)
        self.desktop.click.assert_not_called()

    def test_scroll_reversals_never_enter_game_or_type(self):
        events = [(1, {"action":"down"}), (1.04, {"derived":"buttonDown"}),
                  (1.3, {"action":"up"}), (1.6, {"action":"down"}),
                  (1.8, {"action":"right"}), (2, {"action":"down"})]
        for now, data in events:
            swipe = dict(data, finger="thumb", type="gesture")
            self.assertIsNone(self.mode.gesture_mode(swipe, now))
            self.mode.gesture(swipe, now)
        self.assertEqual(self.desktop.scroll.call_args_list, [call(1),call(-1),call(1),call(1)])
        self.assertEqual(self.mode.mode, "desktop")
        self.desktop.game_key.assert_not_called()
        self.desktop.key.assert_not_called()

    def test_scroll_precedes_ambiguous_double_tap(self):
        for i in range(100):
            swipe = dict(finger="thumb", action="doubletap", derived=("buttonUp","buttonDown")[i%2])
            self.assertIsNone(self.mode.gesture_mode(swipe, 1+i*.09))
            self.mode.gesture(swipe, 1+i*.09)
        self.assertEqual(self.desktop.scroll.call_count, 100)
        self.desktop.game_key.assert_not_called()
        self.assertEqual(self.mode.gesture_mode(dict(finger="thumb",action="doubletap"), 12),"keyboard")

    def test_in_game_swipe_sends_a_single_tap_without_switching_modes(self):
        self.mode.switch("game", 1)
        up = {"type": "gesture", "finger": "thumb", "action": "up", "at": 1_100_000}
        derived = {"type": "gesture", "finger": "thumb", "derived": "buttonUp", "at": 1_100_000}
        self.assertIsNone(self.mode.gesture_mode(up, 1.10))
        self.mode.gesture(up, 1.10, emitted_at=1.15)
        self.mode.gesture(derived, 1.12, emitted_at=1.16)
        self.mode.tick(1.19)
        self.desktop.game_key.assert_called_once_with(0x20, True)
        self.mode.tick(1.21)
        self.assertEqual(self.desktop.game_key.call_args_list, [call(0x20, True), call(0x20, False)])
        self.assertEqual(self.mode.mode, "game")

    def test_game_tap_released_on_window_change(self):
        self.mode.switch("game", 1)
        self.mode.gesture({"type": "gesture", "finger": "thumb", "action": "right"}, 1.10)
        self.desktop.foreground.return_value = 56
        self.mode.tick(1.11)
        self.assertEqual(self.desktop.game_key.call_args_list, [call(ord("E"), True), call(ord("E"), False)])
        self.assertEqual(self.mode.mode, "desktop")

    def test_game_action_cannot_release_an_already_held_movement_key(self):
        self.mode.switch("game", 1)
        self.mode.actions.bindings["up"] = ord("W")
        self.mode.movement.set_armed(True)
        self.mode.movement.held.add(ord("W"))
        self.mode.gesture({"type": "gesture", "finger": "thumb", "action": "up"}, 1.10)
        self.mode.tick(1.21)
        self.desktop.game_key.assert_not_called()
        self.mode.switch("desktop", 1.22)
        self.desktop.game_key.assert_called_once_with(ord("W"), False)
