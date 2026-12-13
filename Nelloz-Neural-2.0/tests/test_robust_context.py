from dataclasses import replace
from importlib.util import find_spec
import unittest

from nelloz.context.schema import Action, Context, Gesture, Sample


class ScrollAncestorTest(unittest.TestCase):
    def test_scans_deeper_same_process_scroll_container(self):
        from types import SimpleNamespace
        from nelloz.context.windows_context import WindowsContext
        target = SimpleNamespace(ProcessId=17, GetParentControl=lambda: None)
        node = target
        for _ in range(8):
            node = SimpleNamespace(ProcessId=17, GetParentControl=lambda parent=node: parent)
        pattern = SimpleNamespace(VerticallyScrollable=True)
        worker = WindowsContext.__new__(WindowsContext)
        worker.pattern = lambda control, _: pattern if control is target else None
        self.assertEqual(worker.scroll_target(node, 17), (target, pattern))
        target.ProcessId = 18
        self.assertEqual(worker.scroll_target(node, 17), (None, None))


@unittest.skipUnless(find_spec("numpy") and find_spec("sklearn"), "optional training dependencies")
class RobustContextTest(unittest.TestCase):
    def test_temporal_features_keep_missing_values_explicit_and_follow_action_order(self):
        import numpy as np
        from nelloz.context.encoder import ACTIONS, WIDTH, encode
        from nelloz.context.model import temporal_features
        first = Context(interaction_history=("copy", "scroll"))
        reversed_ = replace(first, interaction_history=("scroll", "copy"))
        x = np.asarray([encode(value, Gesture()) for value in (Context(), first, reversed_)], dtype=np.float32)
        produced = temporal_features(x)
        np.testing.assert_array_equal(produced[:, :WIDTH], x)
        np.testing.assert_array_equal(produced[0, WIDTH:], 0)
        idx = WIDTH + len(ACTIONS) + ACTIONS.index("scroll")
        self.assertGreater(produced[1, idx], produced[2, idx])

    def test_action_cutoffs_reject_when_validation_support_is_missing(self):
        import numpy as np
        from nelloz.context.robust import action_policy
        p = np.tile([.01, .99], (500, 1))
        y = np.ones(500, dtype=int)
        group = np.zeros(500, dtype=int)
        matrix, data = action_policy(y, p, group, ["no_action", "scroll"])
        self.assertLess(matrix[0, 1], 1)
        self.assertEqual(data["0"]["scroll"]["accepted"], 500)
        self.assertTrue(np.all(matrix[1:] > 1))
        y[:25] = 0
        self.assertTrue(np.all(action_policy(y, p, group, ["no_action", "scroll"])[0] > 1))

    def test_independent_calibration_never_shares_sessions(self):
        from nelloz.context.robust import separate_validation, profile_calibration
        items = [Sample(Context(), Gesture(), Action.SCROLL, f"session-{j}", "test", "observed", float(i), "user")
                 for j in range(10) for i in range(6)]
        pools = separate_validation(items, 4)
        counts = [set(item.session_id for item in pool) for pool in pools]
        self.assertFalse(any(counts[i] & counts[j] for i, j in ((0, 1), (0, 2), (1, 2))))
        x, y, views = profile_calibration(items, ["scroll"], 4)
        self.assertEqual(len(x), len(y))
        self.assertEqual(sum(views.values()), len(items))

    def test_bundled_v3_runs_with_explicit_acceptance_in_shadow(self):
        from nelloz.context.model import Model
        from nelloz.context.models_local import ROBUST_MODEL, bundled_model, qualified
        self.assertEqual(bundled_model(), ROBUST_MODEL)
        model = Model.load(ROBUST_MODEL)
        prediction = model.predict(Context(), Gesture())
        self.assertFalse(prediction.accepted)
        self.assertFalse(model.expects_band_signal)
        self.assertFalse(qualified(ROBUST_MODEL))
