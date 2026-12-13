from dataclasses import dataclass
from enum import StrEnum

from .schema import Action


class Risk(StrEnum):
    OBSERVE = "observe"
    REVERSIBLE = "reversible"
    EXPLICIT = "explicit"
    SENSITIVE = "sensitive"


@dataclass(frozen=True)
class ActionSpec:
    method: str
    risk: Risk
    minimum: float
    capabilities: frozenset[str] = frozenset()
    requires_selection: bool = False


def spec(method, risk=Risk.EXPLICIT, minimum=1., caps=(), selection=False):
    return ActionSpec(method, risk, minimum, frozenset(caps), selection)


REGISTRY = {
    Action.NONE: spec("none", Risk.OBSERVE),
    Action.COPY: spec("copy", selection=True),
    Action.PASTE: spec("paste", Risk.SENSITIVE, caps=("editable",)),
    Action.CUT: spec("cut", Risk.SENSITIVE, selection=True),
    Action.UNDO: spec("undo", Risk.SENSITIVE),
    Action.REDO: spec("redo", Risk.SENSITIVE),
    Action.SCROLL: spec("uia_scroll", Risk.REVERSIBLE, .99, ("scroll",)),
    Action.SELECT: spec("uia_select", caps=("select",)),
    Action.OPEN: spec("uia_invoke", Risk.SENSITIVE, caps=("invoke",)),
    Action.CLOSE: spec("close", Risk.SENSITIVE),
    Action.CONFIRM: spec("uia_invoke", Risk.SENSITIVE, caps=("invoke",)),
    Action.CANCEL: spec("cancel"),
    Action.SEARCH: spec("search"),
    Action.SAVE: spec("save", Risk.SENSITIVE),
    Action.SWITCH_TAB: spec("tabs", caps=("tabs",)),
    Action.SWITCH_APPLICATION: spec("switch_application"),
    Action.ZOOM: spec("zoom"),
    Action.PLAY: spec("media_play"),
    Action.PAUSE: spec("media_pause"),
    Action.VOLUME: spec("volume"),
    Action.NAVIGATION: spec("navigation"),
}


def supports(action, context):
    entry = REGISTRY[action]
    return (context.accessibility and context.enabled is True and context.password is False
            and entry.capabilities.issubset(context.available_actions)
            and (not entry.requires_selection or context.selection_state == "present"))


def is_scroll_gesture(gesture):
    return (gesture.source == "real_band" and gesture.kind in {"rotation", "thumb_hold"}
            and gesture.sign in {-1, 1} and gesture.duration is not None and gesture.duration >= .22
            and gesture.amplitude is not None and gesture.amplitude >= .04
            and (gesture.confidence is None or gesture.confidence >= .95))


def accepts_scroll(prediction, model_threshold):
    accepted = getattr(prediction, "accepted", None)
    return (prediction.confidence >= REGISTRY[Action.SCROLL].minimum and prediction.margin >= .35
            and (accepted if accepted is not None else prediction.confidence >= model_threshold))


class SafetyController:
    def __init__(self):
        self.last = float("-inf")
        self.recent = {}

    def reset(self):
        self.recent.clear()
        self.last = float("-inf")

    def check(self, prediction, gesture, before, now, model_threshold, *, active, qualified, event_id):
        if not active:
            return "shadow"
        if not qualified:
            return "model_requires_real_band_validation"
        if prediction.action == Action.NONE:
            return "no_action"
        entry = REGISTRY[prediction.action]
        # All potentially irreversible or external effects require a separate
        # explicit command. This path can only call a known UIA scroll target.
        if entry.risk != Risk.REVERSIBLE or entry.method != "uia_scroll":
            return "explicit_input_required"
        if not is_scroll_gesture(gesture):
            return "unconfirmed_gesture"
        if (before.context.mode != "desktop" or not before.window or not before.focus_id or not before.hover_id
                or before.context.menu is not False or before.context.dialog is not False
                or not supports(prediction.action, before.context)):
            return "unknown_or_unsupported_context"
        if now - before.observed_at > .15 or not accepts_scroll(prediction, model_threshold):
            return "low_confidence_or_stale_context"
        self.recent = {key: when for key, when in self.recent.items() if now - when < 2}
        if event_id in self.recent or now - self.last < .36:
            return "debounced"
        return "eligible"

    def mark(self, event_id, now):
        self.recent[event_id] = now
        self.last = now


def same_target(before, after):
    return (before.window, before.process, before.focus_id, before.hover_id, before.epoch,
            before.context.menu, before.context.dialog, before.context.password) == (
        after.window, after.process, after.focus_id, after.hover_id, after.epoch,
        after.context.menu, after.context.dialog, after.context.password)


FIXED_KEYS = {
    "copy": (ord("C"), (0x11,)), "paste": (ord("V"), (0x11,)), "cut": (ord("X"), (0x11,)),
    "undo": (ord("Z"), (0x11,)), "redo": (ord("Y"), (0x11,)), "close": (0x73, (0x12,)),
    "cancel": (0x1B, ()), "search": (ord("F"), (0x11,)), "save": (ord("S"), (0x11,)),
}


def fixed_key(method, sign):
    if method in FIXED_KEYS:
        return FIXED_KEYS[method]
    if sign not in {-1, 1}:
        return None
    pair = {
        "tabs": ((0x09, (0x11, 0x10)), (0x09, (0x11,))),
        "switch_application": ((0x09, (0x12, 0x10)), (0x09, (0x12,))),
        "zoom": ((0xBD, (0x11,)), (0xBB, (0x11,))),
        "volume": ((0xAE, ()), (0xAF, ())),
        "navigation": ((0x26, ()), (0x28, ())),
    }.get(method)
    return None if pair is None else pair[sign > 0]
