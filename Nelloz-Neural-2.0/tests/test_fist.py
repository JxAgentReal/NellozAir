import math
import unittest

from nelloz.fist import ClipboardGestures, FistProfile, MuscleFeatures


AMPLITUDES = {
    "rest": (2, 2, 2, 2, 2, 2, 2, 2),
    "fist": (35, 44, 49, 40, 4, 5, 6, 12),
    "open": (4, 5, 4, 7, 42, 49, 40, 12),
}


def event(pose, sequence):
    return {"sequence": sequence, "values": [
        32768 + (-1) ** sample * level
        for sample in range(16) for level in AMPLITUDES[pose]
    ]}


class ClipboardRecorder:
    def __init__(self):
        self.actions = []
        self.selected = True
        self.sequence = 4
        self.confirm = True

    def copy_selected(self):
        if self.selected:
            self.actions.append("copy")
            return self.sequence

    def copy_result(self, previous):
        if self.confirm:
            self.sequence = previous + 1
            return self.sequence

    def paste_clipboard(self, sequence):
        if sequence == self.sequence:
            self.actions.append("paste")
            return True
        return False


class ClipboardTest(unittest.TestCase):
    def setUp(self):
        examples = {name: [[math.log1p(level * 2) for level in values]]
                    for name, values in AMPLITUDES.items()}
        self.desktop = ClipboardRecorder()
        self.gestures = ClipboardGestures(self.desktop, FistProfile.fit(examples))
        self.sequence = 0

    def gesture(self, pose, batches=40):
        for _ in range(batches):
            self.gestures.feed(event(pose, self.sequence), self.sequence / 128)
            self.sequence += 1

    def test_open_needs_confirmed_fist_copy_and_does_not_repeat(self):
        self.gesture("rest")
        self.gesture("open")
        self.assertEqual(self.desktop.actions, [])
        self.gesture("fist", 100)
        self.gesture("rest")
        self.assertEqual(self.desktop.actions, ["copy"])
        self.gesture("open", 100)
        self.assertEqual(self.desktop.actions, ["copy", "paste"])

    def test_no_selection_or_confirmation_never_pastes(self):
        self.desktop.selected = False
        self.gesture("rest")
        self.gesture("fist")
        self.gesture("open")
        self.assertEqual(self.desktop.actions, [])
        self.desktop.selected = True
        self.desktop.confirm = False
        self.gesture("rest")
        self.gesture("fist")
        self.gesture("open")
        self.assertEqual(self.desktop.actions, ["copy"])

    def test_destination_click_keeps_the_confirmed_copy(self):
        self.gesture("rest")
        self.gesture("fist")
        self.gestures.reset_detection()
        self.gesture("rest")
        self.gesture("open")
        self.assertEqual(self.desktop.actions, ["copy", "paste"])

    def test_clipboard_changed_after_copy(self):
        self.gesture("rest")
        self.gesture("fist")
        self.desktop.sequence += 1
        self.gesture("open")
        self.assertEqual(self.desktop.actions, ["copy"])

    def test_emg_gap_restarts_feature_window(self):
        features = MuscleFeatures()
        for sequence in range(7):
            self.assertIsNone(features.feed(event("fist", sequence)))
        self.assertIsNone(features.feed(event("fist", 12)))
        for sequence in range(13, 19):
            self.assertIsNone(features.feed(event("fist", sequence)))
        self.assertIsNotNone(features.feed(event("fist", 19)))
