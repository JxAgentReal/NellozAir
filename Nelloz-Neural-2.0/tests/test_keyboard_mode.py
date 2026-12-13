import string
import unittest

from nelloz.keyboard_mode import ALT, CONTROL, SHIFT, WINDOWS, KeyboardMode


class KeyboardModeTest(unittest.TestCase):
    def setUp(self):
        self.keys = []
        self.labels = []
        self.mode = KeyboardMode(lambda *key: self.keys.append(key), self.labels.append)
        self.mode.enter()
        self.now = 1.0

    def gesture(self, finger, action="unknown", *, after=.25, **fields):
        self.now += after
        return self.mode.feed({"type": "gesture", "finger": finger, "action": action, **fields}, self.now)

    def move(self, *directions):
        for direction in directions:
            self.gesture("thumb", direction)

    def tap(self, finger="index"):
        self.gesture(finger, "tap")

    def test_enter_backspace_and_space_are_adjacent(self):
        self.assertEqual(self.labels, ["Tastatur. Enter"])
        self.tap()
        self.move("right")
        self.tap()
        self.tap("middle")
        self.move("left")
        self.tap()
        self.assertEqual(self.keys, [(0x0D, (), None, False), (0x08, (), None, False),
                                     (0x20, (), " ", False)])

    def test_arrow_and_function_pages_send_windows_virtual_keys(self):
        self.move("down", "right", "right")
        self.tap()
        self.tap("middle")
        self.move("up", "right")
        self.tap()
        self.move("down", "right")
        self.tap()
        self.assertEqual(self.keys, [(0x25, (), None, True), (0x77, (), None, False)])
        self.assertEqual(self.labels[-3:], ["Funktionstasten. F1", "F7", "F8"])

    def test_control_shift_shortcut_applies_to_one_key(self):
        self.move("down", "down")
        self.tap()
        self.move("right")
        self.tap()
        self.move("down", "left")
        self.tap()
        self.move("up", "right", "right")
        self.assertEqual(self.mode.selected.label, "C")
        self.tap()
        self.tap()
        self.assertEqual(self.keys, [(ord("C"), (CONTROL, SHIFT), None, False),
                                     (ord("C"), (), "c", False)])

    def test_windows_shortcut_and_shifted_umlaut(self):
        self.move("down", "down", "right", "right", "right")
        self.tap()
        self.move("down", "left", "left", "left")
        self.tap()
        self.move("right", "right")
        self.assertEqual(self.mode.selected.label, "D")
        self.tap()

        self.tap("middle")
        self.move("down", "down", "right")
        self.tap()
        self.move("down", "left")
        self.tap()
        self.move("left")
        self.tap()
        self.assertEqual(self.keys, [(ord("D"), (WINDOWS,), None, False),
                                     (0xDE, (SHIFT,), "Ä", False)])

    def test_middle_resets_to_enter_and_cancels_pending_modifier(self):
        self.move("down", "down", "right", "right")
        self.tap()
        self.assertEqual(self.mode.modifiers, [ALT])
        self.tap("middle")
        self.tap()
        self.assertEqual(self.keys, [(0x0D, (), None, False)])

    def test_editing_shortcuts_send_native_control_chords(self):
        self.gesture("middle", derived="doubleTap")
        self.assertEqual(self.labels[-1], "Bearbeiten. Rückgängig")
        self.assertEqual(self.keys, [])
        editing_rows = (
            (("Rückgängig", "Z"), ("Wiederholen", "Y"), ("Ausschneiden", "X"), ("Kopieren", "C")),
            (("Einfügen", "V"), ("Alles auswählen", "A"), ("Suchen", "F"), ("Speichern", "S")),
        )
        for index, row in enumerate(editing_rows):
            for label, char in row:
                self.assertEqual(self.mode.selected.label, label)
                self.tap()
                self.assertEqual(self.keys[-1], (ord(char), (CONTROL,), None, False))
                self.move("right")
            if index == 0:
                self.move("down")
        self.tap("middle")
        self.assertEqual(self.mode.selected.label, "Enter")
        self.assertEqual(len(self.keys), 8)

    def test_text_navigation_page_moves_and_selects_with_native_chords(self):
        self.gesture("middle", derived="doubleTap")
        self.move("down", "left")
        self.assertEqual(self.mode.selected.label, "Textnavigation")
        self.tap()
        self.assertEqual(self.labels[-1], "Textnavigation. Ein Wort zurück")
        self.assertEqual(self.keys, [])
        self.tap()
        self.move("left")
        self.tap()
        self.move("down")
        self.tap()
        self.move("down")
        self.tap()
        self.move("right")
        self.tap()
        self.assertEqual(self.keys, [
            (0x25, (CONTROL,), None, True),
            (0x27, (CONTROL, SHIFT), None, True),
            (0x23, (SHIFT,), None, True),
            (0x23, (CONTROL, SHIFT), None, True),
            (0x24, (CONTROL,), None, True),
        ])
        self.tap("middle")
        self.assertEqual(self.mode.selected.label, "Enter")

    def test_rejected_windows_input_is_announced_without_reusing_modifier(self):
        self.mode.send_key = lambda *key: self.keys.append(key) or False
        self.move("down", "down")
        self.tap()
        self.move("up", "up")
        self.tap()
        self.assertEqual(self.labels[-1], "Enter. Windows-Eingabe konnte nicht gesendet werden")
        self.tap()
        self.assertEqual(self.keys, [(0x0D, (CONTROL,), None, False), (0x0D, (), None, False)])

    def test_opening_editing_clears_old_keys_and_ignores_duplicate_contacts(self):
        self.move("down", "down", "right", "right")
        self.tap()
        self.assertEqual(self.mode.modifiers, [ALT])
        self.gesture("middle", "doubletap", synthetic=True)
        self.assertEqual(self.mode.selected.label, "Alt")
        self.gesture("index", "press")
        self.gesture("middle", "doubletap", after=.03)
        self.assertEqual(self.mode.selected.label, "Rückgängig")
        self.gesture("thumb", "left", after=.02)
        self.gesture("middle", after=.02, derived="doubleTap")
        self.gesture("middle", "release", after=.01)
        self.gesture("middle", "tap", after=.01)
        self.assertEqual(self.mode.selected.label, "Kopieren")
        self.gesture("index", "release", after=.01)
        self.assertEqual(self.keys, [])
        self.assertEqual(self.mode.modifiers, [])
        self.tap()
        self.assertEqual(self.keys, [(ord("C"), (CONTROL,), None, False)])

    def test_pinches_and_tap_duplicates_confirm_only_once(self):
        self.gesture("index", "press")
        self.gesture("index", after=.03, derived="buttonPress")
        self.gesture("index", "release", after=.09)
        self.gesture("index", "release", after=.01, derived="buttonRelease")
        self.gesture("index", "tap", after=.04, derived="singleTap")
        self.gesture("index", "tap", after=.25)
        self.gesture("index", after=.02, derived="singleTap")
        self.assertEqual(self.keys, [(0x0D, (), None, False)] * 2)

    def test_repeated_swipes_use_band_time_and_suppress_duplicates(self):
        self.gesture("thumb", "right", at=1_000_000, sequence=10)
        self.gesture("thumb", "right", after=.001, at=1_000_000, sequence=10)
        self.gesture("thumb", derived="buttonRight", after=.001, at=1_020_000, sequence=11)
        self.assertEqual(self.mode.selected.label, "Rücktaste")
        self.gesture("thumb", derived="buttonRight", after=.001, at=1_260_000, sequence=12)
        self.gesture("thumb", derived="buttonRight", after=.001, at=1_380_000, sequence=13)
        self.assertEqual(self.mode.selected.label, "Entfernen")
        self.assertFalse(self.gesture("thumb", "partialLeft"))

    def test_hold_synthetic_and_release_after_clear_do_not_send(self):
        self.gesture("index", "press")
        self.gesture("index", "release", after=1.0)
        self.gesture("index", "tap", after=.03)
        self.gesture("index", "press")
        self.gesture("index", "release", after=.09, synthetic=True)
        self.gesture("index", "tap", after=.03)
        self.gesture("index", "press")
        self.mode.clear()
        self.gesture("index", "release", after=.09)
        self.gesture("index", "tap", after=.03)
        self.gesture("thumb", "right", synthetic=True)
        self.assertEqual(self.mode.selected.label, "Enter")
        self.assertEqual(self.keys, [])

    def test_all_letters_are_available_in_the_letter_page(self):
        self.move("up")
        self.tap()
        labels_seen = set()
        for width in (11, 11, 8):
            for _ in range(width):
                labels_seen.add(self.mode.selected.label)
                self.move("right")
            self.move("down")
        self.assertTrue(set(string.ascii_uppercase + "ÄÖÜ") <= labels_seen)
        self.assertIn("Eszett", labels_seen)


if __name__ == "__main__":
    unittest.main()
