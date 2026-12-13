from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

from nelloz.context.deskforge import role_for_aux
from nelloz.context.schema import Action, Context, Gesture, Sample


MODEL_STACK = find_spec("numpy") and find_spec("sklearn")


class DeskForgeTest(unittest.TestCase):
    def test_unknown_roles_are_not_fabricated(self):
        self.assertEqual(role_for_aux("table column header"), "item")
        self.assertEqual(role_for_aux("radio menu item"), "menu")
        self.assertEqual(role_for_aux("totally unknown"), "unknown")

    @unittest.skipUnless(find_spec("pyarrow"), "optional index dependency")
    def test_only_unique_eligible_clicks_with_observed_effect(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from nelloz.context.deskforge import rows

        one = {"before_key": "s1", "after_key": "s2", "action_type": "click", "action_target_role": "push button",
               "effect": {"changed": False}, "transition_train_eligible": True}
        records = [one, one, {**one, "after_key": "s3", "transition_train_eligible": False},
                   {**one, "after_key": "s4", "effect": {"changed": None}},
                   {**one, "after_key": "s5", "action_type": "other"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.parquet"
            pq.write_table(pa.Table.from_pylist(records), path)
            verified = list(rows(path))
        self.assertEqual([(role, changed) for role, changed, _, _ in verified], [("button", False)])


@unittest.skipUnless(MODEL_STACK, "optional model dependencies")
class WindowsTransferTest(unittest.TestCase):
    def test_expansion_keeps_old_people_and_apps_isolated(self):
        from nelloz.context.generalize import event_key, split_transfer
        contexts = [Context(application_category="reading", focused_element_type="document", accessibility=True)]
        original = [Sample(contexts[0], Gesture(), Action.SCROLL, f"s{u}/{a}", "test", "observed", float(i),
                           f"u{u}", f"a{a}") for u in range(10) for a in range(6) for i in range(25)]
        additional = [replace(s, session_id=s.session_id + "_new") for s in original]
        train, val, test, novel, new_train, new_val, new_test, new_novel, duplicates = split_transfer(
            original, original + additional, 42,
        )
        self.assertEqual(duplicates, len(original))
        self.assertFalse({row.user_id for row in train + new_train} & {row.user_id for row in test + novel + new_test + new_novel})
        self.assertFalse({row.user_id for row in val + new_val} & {row.user_id for row in test + novel + new_test + new_novel})
        self.assertFalse({row.app_id for row in train + new_train} & {row.app_id for row in novel + new_novel})
        self.assertEqual(len({event_key(s) for s in train + new_train}), len(train + new_train))

    def test_stress_views_remove_features_without_mutating_the_sample(self):
        from nelloz.context.generalize import missing_view
        ctx = Context(hovered_element_type="button", cursor_x=.4, cursor_y=.5,
                      interaction_history=("scroll", "copy"), elapsed=.3, available_actions=("invoke",))
        self.assertIsNone(missing_view(ctx, "no_hover").cursor_x)
        self.assertEqual(missing_view(ctx, "cold_start").interaction_history, ())
        self.assertEqual(missing_view(ctx, "sparse").available_actions, ())
        self.assertEqual(ctx.available_actions, ("invoke",))

    def test_auxiliary_feature_uses_only_hover_role(self):
        import numpy as np
        from nelloz.context.encoder import encode
        from nelloz.context.model import affordance_features
        from nelloz.context.schema import ROLES
        x = np.asarray([encode(Context(focused_element_type="link", hovered_element_type="button"), Gesture())])
        prior = np.linspace(.1, .9, len(ROLES))
        self.assertAlmostEqual(affordance_features(x, prior)[0, -1], prior[ROLES.index("button")])

    def test_action_precision_excludes_accepted_no_action(self):
        import numpy as np
        from nelloz.context.train import metrics
        results = metrics(np.asarray([0, 0, 1, 1]), np.asarray([[.99, .01], [.01, .99], [.03, .97], [.8, .2]]),
                          ["no_action", "scroll"], .9)
        self.assertAlmostEqual(results["precision_accepted"], 2 / 3)
        self.assertEqual(results["accepted_action_suggestions"], 2)
        self.assertEqual(results["precision_action_suggestions"], .5)

    def test_shipped_generalized_model_loads_locally_and_remains_unqualified(self):
        from nelloz.context.encoder import encode
        from nelloz.context.model import Model
        from nelloz.context.models_local import GENERALIZED_MODEL, qualified
        model = Model.load(GENERALIZED_MODEL)
        self.assertAlmostEqual(float(model.probabilities([encode(Context(), Gesture())]).sum()), 1)
        self.assertFalse(qualified(GENERALIZED_MODEL))
