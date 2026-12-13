from concurrent.futures import Future
from threading import Event
import unittest
from unittest.mock import Mock, patch

from nelloz.dictation import Dictation
from nelloz.editing import DictationGesture, Editing
from nelloz.fist import ClipboardGestures


class EditingTest(unittest.TestCase):
    def setUp(self):
        self.desktop = Mock()
        self.desktop.edit_target.return_value = (1, (5, 6))
        self.popup = Mock()
        self.editor = Editing(self.desktop, self.popup, Mock())

    def test_selection_opens_once_and_right_right_left_copies(self):
        self.editor.tick(1.0, True)
        self.editor.tick(1.3, True)
        self.popup.show.assert_called_once()
        for side, stamp in (("right", 2.), ("right", 2.2), ("left", 2.4)):
            self.assertTrue(self.editor.click(side, stamp))
        self.desktop.edit_shortcut.assert_called_once_with("copy", "C", (1, (5, 6)))
        self.editor.tick(2.5, True)
        self.popup.show.assert_called_once()

    def test_sequence_cannot_act_in_another_focus(self):
        self.editor.click("right", 1.)
        self.editor.token("R", 1.2)
        self.editor.token("R", 1.4)
        self.desktop.edit_target.return_value = (1, (5, 7))
        self.editor.token("L", 1.6)
        self.desktop.edit_shortcut.assert_not_called()

    def test_middle_finishes_paste_and_deduplicates_firmware_pair(self):
        self.editor.click("right", 1.)
        self.editor.click("right", 1.2)
        self.editor.click("right", 1.4)
        self.editor.middle({"finger": "middle", "derived": "buttonPress"}, 1.5)
        self.editor.middle({"finger": "middle", "derived": "buttonRelease"}, 1.6)
        self.editor.middle({"finger": "middle", "derived": "singleTap"}, 1.65)
        self.desktop.edit_shortcut.assert_called_once_with("paste", "V", (1, (5, 6)))

    def test_cut_is_one_shot(self):
        self.editor.click("right", 1.)
        self.editor.perform("fist_cut")
        self.editor.fist()
        self.editor.fist()
        self.desktop.cut_selected.assert_called_once()
        self.desktop.copy_selected.assert_called_once()


class DictationTest(unittest.TestCase):
    def test_only_deliberate_left_right_left_triggers(self):
        gesture = DictationGesture()
        sequence = (("left", 1.), ("left", 1.03), ("right", 1.20), ("left", 1.5))
        self.assertEqual([gesture.feed({"finger": "thumb", "action": action}, stamp)
                          for action, stamp in sequence], [False, False, False, True])
        self.assertFalse(gesture.feed({"finger": "thumb", "action": "left", "synthetic": True}, 1.8))

    def test_delivery_is_cancelled_when_focus_changes_while_decoding(self):
        speech = Dictation.__new__(Dictation)
        speech.desktop = Mock()
        speech.announce = Mock()
        speech.desktop.empty_focus.return_value = (1, (2,))
        work = Future()
        speech.session = ((1, (1,)), Event(), Event(), work)
        speech.tick(True)
        speech.desktop.empty_focus.return_value = (1, (1,))
        work.set_result("Test")
        speech.tick(True)
        speech.desktop.write_dictation.assert_not_called()


class FistPracticeTest(unittest.TestCase):
    def test_practice_reports_pose_without_clipping(self):
        desktop, profile = Mock(), Mock()
        profile.classify.return_value = "fist"
        gestures = ClipboardGestures(desktop, profile)
        gestures.practice(1.)
        with patch.object(gestures.features, "feed", return_value=(0.,) * 8):
            reports = [gestures.feed({}, stamp) for stamp in (1.1, 1.2, 1.3)]
        self.assertEqual(reports, [None, None, "practice-fist"])
        desktop.copy_selected.assert_not_called()
        desktop.paste_clipboard.assert_not_called()
