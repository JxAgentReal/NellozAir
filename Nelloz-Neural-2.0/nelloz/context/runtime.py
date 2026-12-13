from collections import deque
from dataclasses import asdict
from pathlib import Path
import threading
import time

from .actions import SafetyController
from .learning import LearningStore
from .models_local import CURRENT, bundled_model, qualified, resolve_model, safe_json
from .model import Model
from .neural import NeuralInput
from .schema import Action, Gesture
from .windows_context import WindowsContext


class ContextRuntime:
    def __init__(self, path=None, *, mode="shadow", learning_path=None, inspector=None):
        model_path = Path(path) if path else resolve_model(CURRENT) or bundled_model()
        self.model = Model.load(model_path)
        self.model_path = model_path
        self.mode = mode
        self.learning_path = learning_path
        self.inspector = inspector
        self.learning = None
        self.input = NeuralInput()
        self.safety = SafetyController()
        self.history = deque(maxlen=5)
        self.history_lock = threading.Lock()
        self.allowed = False
        self.generation = 0
        self.last_review = None
        self.serial = 0
        self.last_scroll_probe = (0, float("-inf"))
        # Public models are shadow only. Local, independently validated models
        # use the qualification gate in the on-device version manager.
        self.qualified = mode == "active" and qualified(model_path)
        self.observer = WindowsContext(initialize=self._initialize, finalize=self._finalize)

    def _initialize(self):
        if self.learning_path:
            self.learning = LearningStore(self.learning_path)

    def _finalize(self):
        if self.learning:
            self.learning.close()

    def set_allowed(self, state):
        if state != self.allowed:
            self.generation += 1
            self.allowed = state
            self.input.clear()

    def observe_action(self, action):
        if self.allowed:
            with self.history_lock:
                self.history.append((time.monotonic(), action))

    def explicit_feedback(self, reject=False):
        """Only keyboard commands deliberately issued by the operator label a row."""
        identity = self.last_review
        if identity:
            def label():
                if self.learning and self.last_review == identity:
                    row, prediction = identity
                    self.learning.label(row, Action.NONE if reject else prediction)
                    self.last_review = None
            self.observer.submit(label)

    def feed(self, event, now):
        if not self.allowed:
            return
        gesture = self.input.feed(event, now)
        if gesture is None:
            return
        self.submit_gesture(gesture, now)

    def test_scroll(self, direction, now):
        if self.mode != "shadow" or not self.allowed or direction not in (-1, 1):
            return False
        previous, stamp = self.last_scroll_probe
        if direction != previous or now - stamp >= .14:
            self.last_scroll_probe = direction, now
            self.submit_gesture(Gesture("other", "real_band", sign=direction), now)
        return True

    def submit_gesture(self, gesture, now):
        self.serial += 1
        generation, event_id = self.generation, self.serial
        self.observer.submit(lambda: self.evaluate(gesture, now, generation, event_id))

    def evaluate(self, gesture, arrived, generation, event_id):
        def enabled():
            return self.allowed and self.generation == generation
        if not enabled() or time.monotonic() - arrived > .18:
            return
        with self.history_lock:
            past = [(stamp, action) for stamp, action in self.history if stamp < arrived]
        elapsed = min(arrived - past[-1][0], 5.) if past else None
        snapshot, _ = self.observer.capture("desktop", (action for _, action in past), elapsed)
        if not enabled() or snapshot.context.password is not False:
            return
        begin = time.perf_counter_ns()
        # A context model trained without band channels must use its validated
        # missing-signal path. Retain the actual signal for the live inspector.
        prediction = self.model.predict(snapshot.context, gesture if self.model.expects_band_signal else Gesture())
        model_ms = (time.perf_counter_ns() - begin) / 1e6
        now = time.monotonic()
        decision = self.safety.check(prediction, gesture, snapshot, now, self.model.threshold,
                                     active=self.mode == "active", qualified=self.qualified, event_id=event_id)
        if decision == "eligible":
            self.safety.mark(event_id, now)
            decision = "executed" if self.observer.scroll(snapshot, gesture.sign, enabled) else "context_changed"
            if decision == "executed":
                self.observe_action(prediction.action.value)
        if self.learning:
            identity = self.learning.append(snapshot, gesture, prediction)
            if identity:
                self.last_review = identity, prediction.action
        if self.inspector:
            safe_json(self.inspector, {"context": asdict(snapshot.context), "gesture": asdict(gesture),
                                      "prediction": asdict(prediction), "decision": decision,
                                      "inference_ms": model_ms, "observation_ms": (now - arrived) * 1000.,
                                      "review_id": self.last_review[0] if self.last_review else None})

    def close(self):
        self.set_allowed(False)
        self.observer.close()
