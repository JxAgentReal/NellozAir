import tempfile
import unittest
from pathlib import Path

from nelloz.game_actions import DEFAULT_GAME_BINDINGS, GameActions, load_game_bindings


class GameActionsTest(unittest.TestCase):
    def setUp(self):
        self.sent = []
        self.actions = GameActions(self.sent.append)

    def swipe(self, raw="unknown", derived="unknown", *, at=None, seq=None,
              now=1, finger="thumb", synthetic=False):
        return self.actions.feed({"type": "gesture", "finger": finger, "action": raw,
                                  "derived": derived, "synthetic": synthetic,
                                  "at": at, "sequence": seq}, now)

    def test_default_swipes_emit_space_c_r_e(self):
        for action in ("up", "down", "left", "right"):
            self.assertTrue(self.swipe(action))
        self.assertEqual(self.sent, [0x20, ord("C"), ord("R"), ord("E")])

    def test_thumb_doubletap_is_reserved_and_other_fingers_are_ignored(self):
        self.assertFalse(self.swipe("doubletap", "buttonUp"))
        self.assertFalse(self.swipe("up", "doubleTap"))
        self.assertFalse(self.swipe("up", finger="index"))
        self.assertFalse(self.swipe("partialUp"))
        self.assertEqual(self.sent, [])

    def test_synthetic_swipe_does_not_consume_physical_swipe(self):
        self.assertTrue(self.swipe("up", at=10000, seq=12, synthetic=True))
        self.swipe("up", at=10000, seq=12)
        self.assertEqual(self.sent, [0x20])

    def test_combined_raw_and_derived_event_fires_once(self):
        self.swipe("left", "buttonLeft", at=35000, seq=102)
        self.swipe("left", at=36000, seq=103)
        self.swipe("left", "buttonLeft", at=35000, seq=102)
        self.assertEqual(self.sent, [ord("R")])

    def test_linked_packet_and_its_replay_do_not_consume_next_swipe(self):
        self.swipe("down", at=20000, seq=101)
        self.swipe(derived="buttonDown", at=32000, seq=102)
        self.swipe(derived="buttonDown", at=32000, seq=102)
        self.swipe(derived="buttonDown", at=91500, seq=103)
        self.swipe("down", at=96000, seq=104)
        self.assertEqual(self.sent, [ord("C"), ord("C")])

    def test_several_fast_repeats_using_same_report_source_still_fire(self):
        self.swipe("right", at=31000, seq=101)
        self.swipe("right", at=62000, seq=102)
        self.swipe(derived="buttonRight", at=68000, seq=103)
        self.swipe(derived="buttonRight", at=98000, seq=104)
        self.assertEqual(self.sent, [ord("E"), ord("E")])

    def test_band_time_preserves_delayed_distinct_events_received_together(self):
        self.swipe("up", at=10000, seq=101, now=4)
        self.swipe(derived="buttonUp", at=440000, seq=102, now=4.01)
        self.assertEqual(self.sent, [0x20, 0x20])

    def test_sequence_matches_without_a_timestamp(self):
        self.swipe("right", seq=95, now=3)
        self.swipe(derived="buttonRight", seq=95, now=3.25)
        self.assertEqual(self.sent, [ord("E")])

    def test_exact_cross_source_pair_remembers_both_packet_identities(self):
        self.swipe("left", at=10000, seq=1)
        self.swipe(derived="buttonLeft", at=20000, seq=1)
        self.swipe(derived="buttonLeft", at=20000, seq=2)
        self.swipe("left", at=31000, seq=3)
        self.assertEqual(self.sent, [ord("R"), ord("R")])

    def test_can_use_receipt_time_without_hardware_timestamp(self):
        self.swipe(derived="buttonDown", now=2.0)
        self.swipe("down", now=2.04)
        self.swipe("down", now=2.10)
        self.assertEqual(self.sent, [ord("C"), ord("C")])

    def test_clear_forgets_old_gesture_identifiers(self):
        self.swipe("left", at=10000, seq=1)
        self.actions.clear()
        self.swipe("left", at=10000, seq=1)
        self.assertEqual(self.sent, [ord("R"), ord("R")])

    def test_partial_binding_override_with_null_disables_one_direction(self):
        self.actions = GameActions(self.sent.append, {"up": "F5", "left": None, "right": "RightCtrl"})
        self.swipe("up")
        self.assertTrue(self.swipe("left"))
        self.swipe("down")
        self.swipe("right")
        self.assertEqual(self.sent, [0x74, ord("C"), 0xA3])

    def test_missing_file_returns_independent_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            default = load_game_bindings(path)
            default["up"] = None
            self.assertEqual(load_game_bindings(), DEFAULT_GAME_BINDINGS)
            self.assertFalse(path.exists())

    def test_loads_a_json_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            path.write_text('{"down":"LeftShift","left":32,"right":null}', encoding="utf-8-sig")
            self.assertEqual(load_game_bindings(path), {"up": 0x20, "down": 0xA0,
                                                        "left": 0x20, "right": None})

    def test_rejects_malformed_json_and_invalid_chords(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "game.json"
            path.write_text('{"down":', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON"):
                load_game_bindings(path)
        for bindings in ([], {"up": True}, {"down": 0}, {"left": "CTRL+C"}, {"north": "N"}):
            with self.subTest(bindings=bindings), self.assertRaises(ValueError):
                GameActions(self.sent.append, bindings)


if __name__ == "__main__":
    unittest.main()
