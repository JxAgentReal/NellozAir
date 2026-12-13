import math
import unittest

from nelloz.calibration import average_roll
from nelloz.controls import Bilingual, Contacts, Handwriting, Pointer


class DesktopRecording:
    def __init__(self):
        self.operations = []

    def move(self, dx, dy):
        self.operations.append(("move", dx, dy))

    def click(self, side):
        self.operations.append(("click", side))

    def button(self, side, down):
        self.operations.append(("button", side, down))

    def word(self, text, focus):
        self.operations.append(("word", text, focus))

    def scroll(self, steps):
        self.operations.append(("scroll", steps))

    def enter(self):
        self.operations.append(("enter",))


class ControlsTest(unittest.TestCase):
    def setUp(self):
        self.desktop = DesktopRecording()
        self.contacts = Contacts(self.desktop, Pointer(self.desktop))

    def motion(self, angle, timestamp, *, palm_up=False, vertical=False):
        r = math.radians(angle / 2)
        p = math.radians(142 / 2) if palm_up else 0
        c, s, cp, sp = math.cos(r), math.sin(r), math.cos(p), math.sin(p)
        values = [c*cp, s*cp, c*sp, s*sp] if vertical else [c*cp, -s*sp, c*sp, s*cp]
        self.contacts.motion({"type": "orientation", "at": int(timestamp * 1e6),
                              "values": values}, timestamp)

    def test_relaxed_hand_moves_the_pointer_without_a_pinch(self):
        self.motion(0, 1)
        self.motion(-1, 1.01)
        self.assertGreater(self.desktop.operations[0][1], 0)
        self.assertEqual([op[0] for op in self.desktop.operations], ["move"])

    def test_index_tap_or_reverse_tap_and_duplicate_event(self):
        self.motion(0, .99)
        self.contacts.contact(True, 1)
        self.contacts.contact(False, 1.1)
        self.contacts.gesture({"finger": "index", "action": "tap"}, 1.11)
        self.motion(0, 1.19, palm_up=True)
        self.contacts.contact(True, 1.2)
        self.contacts.contact(False, 1.31)
        self.assertEqual(self.desktop.operations, [("click", "left"), ("click", "right")])

    def test_middle_finger_is_ignored(self):
        self.motion(0, 1)
        for action in ("press", "release", "tap"):
            self.contacts.gesture({"finger": "middle", "action": action}, 1.1)
        self.assertEqual(self.desktop.operations, [])

    def test_middle_pinch_emits_enter_once_after_one_second(self):
        self.motion(0, .99)
        self.contacts.gesture({"finger": "middle", "action": "press"}, 1)
        for frame in range(1, 21):
            now = 1 + .05 * frame
            self.motion(0, now)
            self.contacts.tick(now)
        self.assertEqual(self.desktop.operations, [])
        for frame in range(21, 33):
            now = 1 + .05 * frame
            self.motion(0, now)
            self.contacts.tick(now)
        self.contacts.gesture({"finger": "middle", "action": "release"}, 2.67)
        self.assertEqual(self.desktop.operations, [("enter",)])

    def test_scroll_chord_never_turns_into_enter_when_index_is_released(self):
        self.motion(0, 1)
        self.contacts.gesture({"finger": "middle", "action": "press"}, 1.01)
        self.contacts.gesture({"finger": "index", "action": "press"}, 1.04)
        for frame in range(1, 55):
            now = 1.04 + .025 * frame
            self.motion(0, now)
            self.contacts.tick(now)
        self.contacts.gesture({"finger": "index", "action": "release"}, 2.4)
        for frame in range(1, 10):
            now = 2.4 + .05 * frame
            self.motion(0, now)
            self.contacts.tick(now)
        self.assertEqual(self.desktop.operations, [])

    def test_drag_with_index_pinch_and_release_on_pause(self):
        self.motion(0, .99)
        self.contacts.contact(True, 1)
        self.motion(0, 1.04)
        self.motion(-3, 1.10)
        self.contacts.clear()
        self.assertEqual([op[0] for op in self.desktop.operations], ["button", "move", "button"])
        self.assertEqual(self.desktop.operations[-1], ("button", "left", False))

    def test_signal_gap_releases_drag(self):
        self.motion(0, .99)
        self.contacts.contact(True, 1)
        self.motion(0, 1.04)
        self.motion(-3, 1.10)
        self.contacts.tick(1.40)
        self.assertEqual([op[0] for op in self.desktop.operations], ["button", "move", "button"])
        self.assertEqual(self.desktop.operations[-1], ("button", "left", False))

    def test_stationary_long_pinch_opens_one_context_menu(self):
        self.motion(0, .99)
        self.contacts.contact(True, 1)
        for n in range(1, 41):
            now = 1 + .02 * n
            self.motion(0, now)
            self.contacts.tick(now)
        self.motion(-4, 1.82)
        self.contacts.contact(False, 1.84)
        self.contacts.gesture({"finger": "index", "action": "tap"}, 1.85)
        self.assertEqual(self.desktop.operations, [("click", "right")])

    def test_stale_frames_do_not_trigger_context_menu(self):
        self.motion(0, .99)
        self.contacts.contact(True, 1)
        self.motion(0, 1.5)
        self.contacts.tick(1.66)
        self.contacts.contact(False, 1.67)
        self.assertEqual(self.desktop.operations, [])

    def test_reverse_pinch_scrolls_in_both_vertical_directions(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                self.setUp()
                self.motion(0, .99, palm_up=True, vertical=True)
                self.contacts.contact(True, 1)
                for frame in range(1, 12):
                    self.motion(direction * frame * 2, 1 + frame * .02, palm_up=True, vertical=True)
                self.contacts.contact(False, 1.23)
                self.assertTrue(self.desktop.operations)
                self.assertTrue(all(op == "scroll" and direction * steps > 0
                                    for op, steps in self.desktop.operations))

    def test_reverse_tap_emits_right_click_with_ordinary_contact_time(self):
        self.motion(0, .99, palm_up=True)
        self.contacts.contact(True, 1)
        for frame in range(1, 12):
            self.motion(0, 1 + frame * .027, palm_up=True)
        self.contacts.contact(False, 1.31)
        self.assertEqual(self.desktop.operations, [("click", "right")])

    def test_short_clicks_survive_an_accidental_middle_contact(self):
        for palm_up, expected in ((False, "left"), (True, "right")):
            with self.subTest(palm_up=palm_up):
                self.setUp()
                self.motion(0, .99, palm_up=palm_up, vertical=True)
                self.contacts.gesture({"finger": "index", "action": "press"}, 1)
                self.contacts.gesture({"finger": "middle", "action": "press"}, 1.015)
                self.motion(2, 1.07, palm_up=palm_up, vertical=True)
                self.motion(3, 1.13, palm_up=palm_up, vertical=True)
                self.contacts.gesture({"finger": "index", "action": "release"}, 1.14)
                self.assertEqual(self.desktop.operations, [("click", expected)])

    def test_old_middle_contact_does_not_consume_edge_or_tap_only_clicks(self):
        self.motion(0, 1)
        self.contacts.gesture({"finger": "middle", "action": "press"}, 1.01)
        self.motion(0, 1.32)
        self.contacts.gesture({"finger": "index", "action": "press"}, 1.33)
        self.contacts.gesture({"finger": "index", "action": "release"}, 1.4)
        self.motion(0, 1.62, palm_up=True)
        self.contacts.gesture({"finger": "index", "action": "tap"}, 1.63)
        self.assertEqual(self.desktop.operations, [("click", "left"), ("click", "right")])

    def test_scroll_chord_works_in_either_order_and_stops_on_first_release(self):
        for fingers, sign in ((("index", "middle"), 1), (("middle", "index"), -1)):
            with self.subTest(fingers=fingers):
                self.setUp()
                self.motion(0, 1, vertical=True)
                self.contacts.gesture({"finger": fingers[0], "action": "press"}, 1.01)
                self.contacts.gesture({"finger": fingers[1], "action": "press"}, 1.03)
                for frame in range(1, 12):
                    self.motion(sign * frame, 1.03 + frame * .02, vertical=True)
                expected = list(self.desktop.operations)
                self.assertTrue(expected)
                self.assertTrue(all(kind == "scroll" and amount * sign > 0 for kind, amount in expected))
                self.contacts.gesture({"finger": "middle", "action": "release"}, 1.255)
                self.motion(sign * 13, 1.28, vertical=True)
                self.contacts.gesture({"finger": "index", "action": "release"}, 1.29)
                self.assertEqual(self.desktop.operations, expected)

    def test_click_after_scrolling_with_missing_middle_release(self):
        self.motion(0, 1, vertical=True)
        self.contacts.gesture({"finger": "index", "action": "press"}, 1.01)
        self.contacts.gesture({"finger": "middle", "action": "press"}, 1.02)
        for frame in range(1, 15):
            self.motion(frame * .35, 1.02 + frame * .02, vertical=True)
        self.assertTrue(any(op[0] == "scroll" for op in self.desktop.operations))
        self.contacts.gesture({"finger": "index", "action": "release"}, 1.31)
        self.desktop.operations.clear()
        self.motion(5, 1.34, palm_up=True, vertical=True)
        self.contacts.gesture({"finger": "index", "action": "press"}, 1.36)
        self.contacts.gesture({"finger": "index", "action": "release"}, 1.46)
        self.assertEqual(self.desktop.operations, [("click", "right")])

    def test_pinch_requires_recent_palm_orientation(self):
        self.motion(0, .70)
        self.contacts.contact(True, 1)
        self.contacts.contact(False, 1.1)
        self.assertEqual(self.desktop.operations, [])


def scores(index):
    values = [-12.0] * 100
    values[index] = -0.5
    return values


class WritingTest(unittest.TestCase):
    def test_fragmented_name_with_digit_substitution_is_inserted_once(self):
        from nelloz.controls import SPACE, SYMBOLS
        from nelloz.lfm import WordOutput

        frequencies = {"1sa": 1.28, "isa": 3.59, "b": 5.48, "el": 4.56, "isabel": 3.65}
        for first in ("1sa", "isa"):
            with self.subTest(first=first):
                desktop = DesktopRecording()
                output = WordOutput(desktop)
                self.addCleanup(output.close)
                writer = Handwriting(
                    desktop, Bilingual(lambda word, lang: frequencies.get(word.lower(), 0)), output=output)
                for position, piece in enumerate((first, "b", "el")):
                    now = 1 + .68 * position
                    stream = sum((scores(SYMBOLS.index(char)) for char in piece), [])
                    writer.push(stream + scores(SPACE) + scores(99), now, "field")
                    writer.tick(now + .6, "field")
                    self.assertEqual(desktop.operations, [])
                writer.tick(now + 1.06, "field")
                self.assertEqual(desktop.operations, [("word", "Isabel ", "field")])

    def test_keeps_ordinary_short_words_and_ordinal_numbers_separate(self):
        from nelloz.controls import SPACE, SYMBOLS

        desktop = DesktopRecording()
        language = Bilingual(lambda word, lang: 5.0 if word in ("1st", "of", "may") else 0)
        writer = Handwriting(desktop, language)
        stream = []
        for piece in ("1st", "of", "may"):
            stream.extend(sum((scores(SYMBOLS.index(char)) for char in piece), []))
            stream.extend(scores(SPACE) + scores(99))
        writer.push(stream, 1, "field")
        self.assertEqual(desktop.operations, [("word", part + " ", "field") for part in ("1st", "of", "may")])

    def test_spurious_spaces_between_letters_reconstruct_a_name_before_insertion(self):
        from nelloz.controls import SPACE, SYMBOLS
        from nelloz.lfm import WordOutput

        desktop = DesktopRecording()
        language = Bilingual(lambda word, lang: 3.65 if word.lower() == "isabel" else 0)
        output = WordOutput(desktop)
        self.addCleanup(output.close)
        writer = Handwriting(desktop, language, output=output)
        for offset, char in enumerate("isabal"):
            now = 1 + .68 * offset
            writer.push(scores(SYMBOLS.index(char)) + scores(SPACE) + scores(99), now, "field")
            writer.tick(now + .6, "field")
            self.assertEqual(desktop.operations, [])
        writer.tick(now + 1.06, "field")
        self.assertEqual(desktop.operations, [("word", "Isabel ", "field")])

    def test_single_letter_pause_preserves_a_real_word_break(self):
        from nelloz.controls import SPACE, SYMBOLS
        from nelloz.lfm import WordOutput

        desktop = DesktopRecording()
        output = WordOutput(desktop)
        self.addCleanup(output.close)
        writer = Handwriting(desktop, Bilingual(), output=output)
        writer.push(scores(8) + scores(SPACE) + scores(99), 1, "field")
        writer.push(sum((scores(SYMBOLS.index(char)) for char in "am."), []), 1.38, "field")
        writer.tick(1.92, "field")
        self.assertEqual(desktop.operations, [("word", "I ", "field"), ("word", "am. ", "field")])

    def test_only_whole_word_on_pause_and_with_same_focus(self):
        desktop = DesktopRecording()
        writer = Handwriting(desktop, Bilingual())
        writer.push(scores(7) + scores(4) + scores(11) + scores(99) + scores(11) + scores(14),
                    1, (42, (1,)))
        self.assertTrue(writer.writing)
        writer.tick(1.51, (42, (1,)))
        self.assertEqual(desktop.operations, [])
        writer.tick(1.53, (42, (1,)))
        self.assertEqual(desktop.operations, [("word", "hello ", (42, (1,)))])

    def test_switching_field_discards_uncommitted_word(self):
        desktop = DesktopRecording()
        writer = Handwriting(desktop, Bilingual())
        writer.push(scores(0) + scores(1), 1, "field1")
        writer.tick(2, "field2")
        self.assertEqual(desktop.operations, [])
        self.assertFalse(writer.writing)

    def test_bilingual_umlaut_and_english(self):
        words = {("schön", "de"): 5, ("hello", "en"): 6}
        bilingual = Bilingual(lambda word, lang: words.get((word, lang), 0))
        self.assertEqual(bilingual.best("schon"), "schön")
        self.assertEqual(bilingual.best("hello"), "hello")


class CalibrationTest(unittest.TestCase):
    def test_palm_angle_averages_across_wrap(self):
        self.assertAlmostEqual(abs(average_roll([-179, 179] * 45)), 180)

    def test_moving_hand_is_rejected(self):
        with self.assertRaises(RuntimeError):
            average_roll([-10, 40] * 45)


if __name__ == "__main__":
    unittest.main()
