from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

from nelloz.context.actions import REGISTRY, SafetyController, Risk, same_target
from nelloz.context.datasets import convert_session, convert_structured, read_jsonl
from nelloz.context.encoder import WIDTH, encode
from nelloz.context.learning import LearningStore
from nelloz.context.motion_trace import MotionTrace
from nelloz.context.neural import NeuralInput
from nelloz.context.schema import Action, Context, Gesture, Snapshot

try:
    import numpy as np
except ImportError:
    np = None


class PhysicalTest(unittest.TestCase):
    def test_tap_does_not_create_special_event(self):
        neural = NeuralInput()
        neural.feed({"type": "gesture", "finger": "thumb", "action": "press"}, 0.)
        self.assertIsNone(neural.feed({"type": "gesture", "finger": "thumb", "action": "release"}, .1))

    def test_held_thumb_uses_real_signal_and_leaves_confidence_missing(self):
        neural = NeuralInput()
        neural.feed({"type": "gesture", "finger": "thumb", "action": "press"}, 0.)
        for i in range(30):
            neural.feed({"type": "gyro", "at": i * 10_000, "values": [200., 0., 0.]}, i / 100)
        gesture = neural.feed({"type": "gesture", "finger": "thumb", "derived": "buttonHoldRelease"}, .32)
        self.assertEqual((gesture.kind, gesture.source, gesture.confidence, gesture.sign), ("rotation", "real_band", None, 1))

    def test_motion_recording_requires_operator_phase(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            trace = MotionTrace(path)
            trace.feed({"type": "gyro", "at": 1, "values": [0., 0., 0.]})
            trace.next_phase()
            trace.feed({"type": "gyro", "at": 2, "values": [0., 0., 0.], "unwanted": "text"})
            trace.close()
            output = json.loads(path.read_text())
            self.assertEqual(output, {"type": "gyro", "at": 2, "values": [0., 0., 0.], "phase": "rest"})


class DatasetTest(unittest.TestCase):
    def test_input_comes_from_strictly_prior_row(self):
        rows = [
            {"timestamp": 10., "event": {"type": "key_press", "key": "z"},
             "element_under_keyboard_focus": {"control_type": "Button"}},
            {"timestamp": 11., "event": {"type": "hotkey", "combo": "Ctrl+C"},
             "element_under_keyboard_focus": {"control_type": "Edit", "name": "private text"}},
            {"timestamp": 12., "event": {"type": "scroll"},
             "element_under_keyboard_focus": {"control_type": "Document"}},
        ]
        copy, scroll = convert_session("SU/SU1/2", [rows])
        self.assertEqual(copy.target, Action.COPY)
        self.assertEqual(copy.context.focused_element_type, "button")
        self.assertEqual(copy.context.interaction_history, ())
        self.assertEqual(scroll.context.focused_element_type, "edit")
        self.assertEqual(scroll.context.interaction_history, ("copy",))
        self.assertEqual(scroll.gesture, Gesture())
        self.assertNotIn("private text", repr(scroll))
        self.assertEqual(len(encode(scroll.context, scroll.gesture)), WIDTH)

    def test_generic_import_strips_raw_text_and_claimed_real_gestures(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out = (Path(temp) / name for name in ("source.jsonl", "out.jsonl"))
            row = {"timestamp": 4, "session_id": "input", "context_features": {"focused_element_type": "edit",
                                                                                 "name": "private text"},
                   "gesture": {"kind": "rotation", "source": "real_band"}, "target_action": "copy"}
            source.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            result = convert_structured(source, out, "case/test", "MIT")
            sample, = read_jsonl(out)
            self.assertEqual(result["examples"], 1)
            self.assertEqual(sample.gesture.source, "missing")
            self.assertNotIn("private text", out.read_text())


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.controller = SafetyController()
        self.context = Context(mode="desktop", available_actions=("scroll", "invoke", "editable"),
                               accessibility=True, password=False, enabled=True, menu=False, dialog=False)
        self.snap = Snapshot(self.context, 3, 42, (1,), (2,), observed_at=1.0, epoch=1)
        self.gesture = Gesture("rotation", "real_band", None, .4, .2, 1)

    def check(self, action=Action.SCROLL, **kwargs):
        from types import SimpleNamespace
        args = dict(active=True, qualified=True, event_id=1)
        args.update(kwargs)
        return self.controller.check(SimpleNamespace(action=action, confidence=.999, margin=.95),
                                     self.gesture, self.snap, 1.02, .99, **args)

    def test_only_confirmed_scroll_is_eligible_for_automation(self):
        self.assertEqual(self.check(), "eligible")
        for action in set(Action) - {Action.SCROLL, Action.NONE}:
            self.assertNotEqual(REGISTRY[action].risk, Risk.REVERSIBLE)
            self.assertEqual(self.check(action), "explicit_input_required")
        self.assertEqual(self.check(qualified=False), "model_requires_real_band_validation")

    def test_debounces_and_checks_window_epoch(self):
        self.controller.mark(1, 1.01)
        self.assertEqual(self.check(), "debounced")
        self.assertFalse(same_target(self.snap, replace(self.snap, hover_id=(3,))))
        self.assertFalse(same_target(self.snap, replace(self.snap, epoch=2)))

    def test_calibrated_abstention_controls_scroll_eligibility(self):
        from types import SimpleNamespace
        for accepted, expected in ((True, "eligible"), (False, "low_confidence_or_stale_context")):
            prediction = SimpleNamespace(action=Action.SCROLL, confidence=.999, margin=.95, accepted=accepted)
            result = self.controller.check(prediction, self.gesture,
                                           self.snap, 1.02, 1.01, active=True, qualified=True, event_id=1)
            self.assertEqual(result, expected)

    def test_password_and_unknown_controls_reject(self):
        self.snap = replace(self.snap, context=replace(self.context, password=True))
        self.assertEqual(self.check(), "unknown_or_unsupported_context")

    def test_personal_labels_require_review_and_do_not_save_password_context(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            db = LearningStore(Path(temp) / "local.sqlite3")
            try:
                pred = SimpleNamespace(action=Action.SCROLL, confidence=.99, margin=.9)
                self.assertIsNone(db.append(replace(self.snap, context=replace(self.context, password=True)),
                                            self.gesture, pred))
                identity = db.append(self.snap, self.gesture, pred)
                self.assertEqual(list(db.samples()), [])
                self.assertTrue(db.label(identity, Action.NONE))
                sample, = db.samples()
                self.assertEqual(sample.target, Action.NONE)
                self.assertEqual(sample.label_quality, "corrected")
            finally:
                db.close()


@unittest.skipIf(np is None, "optional model dependencies")
class ModelTest(unittest.TestCase):
    def test_decision_features_use_only_canonical_role_and_previous_action(self):
        from nelloz.context.decision_features import DecisionFeatures, FEATURE_COUNT
        from nelloz.context.encoder import ACTIONS
        from nelloz.context.schema import ROLES
        scroll = ACTIONS.index("scroll") + 1
        focus, hover = ROLES.index("edit"), ROLES.index("document")
        base = Context(focused_element_type="edit", hovered_element_type="document",
                       interaction_history=("copy", "scroll"), cursor_x=.2)
        variants = [base, replace(base, cursor_x=.9, elapsed=4), replace(base, hovered_element_type="link")]
        x = np.asarray([encode(context, Gesture()) for context in variants], dtype=np.float32)
        features = DecisionFeatures([[focus, hover, scroll, [1.] * FEATURE_COUNT],
                                     [0, 0, scroll, [2.] * FEATURE_COUNT]])
        projected = features.append(x)
        np.testing.assert_array_equal(projected[:, :WIDTH], x)
        np.testing.assert_array_equal(projected[:, WIDTH:], np.repeat([[1.], [1.], [2.]], FEATURE_COUNT, axis=1))

    def test_shipped_model_runs_and_roundtrips_with_rollback(self):
        from nelloz.context.model import Model
        from nelloz.context.models_local import DEFAULT_MODEL, activate, import_model, qualified, resolve_model, rollback
        model = Model.load(DEFAULT_MODEL)
        self.assertAlmostEqual(float(model.probabilities([encode(Context(), Gesture())]).sum()), 1)
        self.assertFalse(qualified(DEFAULT_MODEL))
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            for name in ("one", "two"):
                import_model(directory, name, DEFAULT_MODEL)
                activate(directory, name)
            self.assertEqual(rollback(directory), "one")
            self.assertEqual(resolve_model(directory).parent.name, "one")

    def test_exported_candidates_all_run(self):
        from nelloz.context.model import Model
        from nelloz.context.models_local import DEFAULT_MODEL
        for family in ("gbdt", "mlp", "gated", "temporal"):
            model = Model.load(DEFAULT_MODEL.with_name(f"model-{family}.json"))
            self.assertEqual(model.family, family)
            self.assertAlmostEqual(float(model.probabilities([encode(Context(), Gesture())]).sum()), 1, places=6)

    @unittest.skipUnless(find_spec("sklearn"), "optional training dependencies")
    def test_user_and_application_holdouts_do_not_overlap_fitting(self):
        from nelloz.context.schema import Sample
        from nelloz.context.train import partition
        rows = [Sample(Context(), Gesture(), Action.SCROLL, f"{i}-{j}", "test", "observed", 0.,
                       f"u{i}", f"a{j}") for i in range(10) for j in range(6)]
        tr, va, te, novel, _, _ = partition(rows, 5)
        groups = [set(row.user_id for row in split) for split in (tr, va, te)]
        self.assertFalse(groups[0] & groups[1] or groups[1] & groups[2] or groups[0] & groups[2])
        self.assertFalse({row.app_id for row in tr} & {row.app_id for row in novel})
