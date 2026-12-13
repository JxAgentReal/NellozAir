import unittest

from nelloz.context.browser_scroll import convert_web_log
from nelloz.context.schema import Action, Gesture


class BrowserScrollImportTest(unittest.TestCase):
    def test_only_previous_dimensions_and_events_reach_features(self):
        events = [
            {"type": "mouse_click", "timestamp": 1000, "element": {"tag": "input"}},
            {"type": "scroll", "timestamp": 2200, "documentHeight": 3000, "windowHeight": 700},
            {"type": "scroll", "timestamp": 2250, "documentHeight": 3000, "windowHeight": 700},
            {"type": "mouse_click", "timestamp": 3600, "element": {"tag": "textarea"}},
        ]
        examples = list(convert_web_log("SU/SU1/2/web_logs/web_tab1.json", {"interactions": events}))
        positive, negative = examples
        self.assertEqual(positive.target, Action.SCROLL)
        self.assertEqual(positive.context.available_actions, ())
        self.assertEqual(positive.context.interaction_history, ())
        self.assertEqual(negative.target, Action.NONE)
        self.assertEqual(negative.context.available_actions, ("scroll",))
        self.assertEqual(negative.context.interaction_history, ("scroll",))
        self.assertEqual(negative.context.focused_element_type, "unknown")
        self.assertEqual(positive.gesture, Gesture())
