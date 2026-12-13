import sys
import unittest
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "win32", "Windows input API")
class WindowsClickTest(unittest.TestCase):
    def test_game_keys_hold_and_release_physical_scancodes(self):
        from nelloz import windows
        sequence = []
        def capture(events):
            sequence.extend((event.data.keyboard.scan, event.data.keyboard.flags) for event in events)
            return len(events)

        with (patch.object(windows, "GetAsyncKeyState", return_value=0),
              patch.object(windows, "inputs", side_effect=capture)):
            desktop = windows.Desktop(writing=False)
            desktop.game_key(ord("W"), True)
            desktop.game_key(ord("D"), True)
            desktop.game_key(ord("W"), False)
            desktop.game_key(ord("D"), False)
        self.assertEqual(sequence, [(0x11, 8), (0x20, 8), (0x11, 10), (0x20, 10)])

    def test_extended_game_key_uses_its_original_scancode_for_release(self):
        from nelloz import windows
        sequence = []
        def capture(events):
            sequence.extend((event.data.keyboard.scan, event.data.keyboard.flags) for event in events)
            return len(events)

        with (patch.object(windows, "GetAsyncKeyState", return_value=0),
              patch.object(windows, "keyboard_layout", return_value=1),
              patch.object(windows, "MapVirtualKey", return_value=0xE04B) as mapping,
              patch.object(windows, "inputs", side_effect=capture)):
            desktop = windows.Desktop(writing=False)
            self.assertTrue(desktop.game_key(0x25, True))
            self.assertTrue(desktop.game_key(0x25, False))
        mapping.assert_called_once_with(0x25, 4, 1)
        self.assertEqual(sequence, [(0x4B, 9), (0x4B, 11)])

    def test_tap_combination_releases_only_keys_accepted_by_windows(self):
        from nelloz import windows
        with (patch.object(windows, "GetForegroundWindow", return_value=42),
              patch.object(windows, "GetAsyncKeyState", return_value=0),
              patch.object(windows, "inputs", side_effect=(1, 1)) as send):
            self.assertFalse(windows.Desktop(writing=False).key(ord("C"), (0x11,)))
        cleanup = send.call_args_list[1].args[0]
        self.assertEqual([(i.data.keyboard.key, i.data.keyboard.flags) for i in cleanup], [(0x11, 2)])

    def test_enter_sends_return_down_and_up(self):
        from nelloz import windows
        keys = []

        def capture(events):
            keys.extend((event.data.keyboard.key, event.data.keyboard.flags) for event in events)
            return len(events)

        with patch.object(windows, "inputs", side_effect=capture):
            windows.Desktop(writing=False).enter()
        self.assertEqual(keys, [(0x0D, 0), (0x0D, 2)])

    def test_right_click_sends_down_then_up(self):
        from nelloz import windows
        flags = []

        def capture(events):
            flags.extend(event.data.mouse.flags for event in events)
            return len(events)

        with patch.object(windows, "inputs", side_effect=capture):
            windows.Desktop(writing=False).click("right")
        self.assertEqual(flags, [0x08, 0x10])

    def test_right_click_releases_the_button_after_partial_delivery(self):
        from nelloz import windows
        with patch.object(windows, "inputs", side_effect=(1, 1)) as send:
            windows.Desktop(writing=False).click("right")
        self.assertEqual(send.call_args_list[1].args[0][0].data.mouse.flags, 0x10)
