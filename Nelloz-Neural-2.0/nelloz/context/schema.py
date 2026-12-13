from dataclasses import dataclass, field
from enum import StrEnum
import math


class Action(StrEnum):
    NONE = "no_action"
    COPY = "copy"
    PASTE = "paste"
    CUT = "cut"
    UNDO = "undo"
    REDO = "redo"
    SCROLL = "scroll"
    SELECT = "select"
    OPEN = "open"
    CLOSE = "close"
    CONFIRM = "confirm"
    CANCEL = "cancel"
    SEARCH = "search"
    SAVE = "save"
    SWITCH_TAB = "switch_tab"
    SWITCH_APPLICATION = "switch_application"
    ZOOM = "zoom"
    PLAY = "play"
    PAUSE = "pause"
    VOLUME = "volume"
    NAVIGATION = "navigation"


ROLES = ("unknown", "window", "document", "edit", "button", "link", "list",
         "item", "tab", "menu", "dialog", "slider", "check", "image", "text", "pane")
CATEGORIES = ("unknown", "reading", "editing", "collection", "dialog", "menu", "media")
CAPABILITIES = ("scroll", "invoke", "select", "editable", "text", "range", "expand", "toggle", "tabs")
MODES = ("unknown", "desktop", "keyboard", "game")
GESTURES = ("missing", "thumb_hold", "rotation", "confirm", "other")
GESTURE_SOURCES = ("missing", "synthetic", "real_band")
SELECTIONS = ("unknown", "none", "present")


def category_for(role, capabilities, *, menu=False, dialog=False):
    if menu or role == "menu":
        return "menu"
    if dialog or role == "dialog":
        return "dialog"
    if "editable" in capabilities or role == "edit":
        return "editing"
    if role in {"list", "item", "tab"}:
        return "collection"
    if role == "document" or "text" in capabilities:
        return "reading"
    return "unknown"


def bounded(value, lo=0.0, hi=1.0):
    if isinstance(value, (int, float)) and math.isfinite(value):
        return min(hi, max(lo, float(value)))
    return None


@dataclass(frozen=True)
class Context:
    application_category: str = "unknown"
    focused_element_type: str = "unknown"
    hovered_element_type: str = "unknown"
    available_actions: tuple[str, ...] = ()
    selection_state: str = "unknown"
    mode: str = "unknown"
    menu: bool | None = None
    dialog: bool | None = None
    enabled: bool | None = None
    password: bool | None = None
    accessibility: bool = False
    # Window-relative coordinates. Absolute coordinates and handles stay transient.
    cursor_x: float | None = None
    cursor_y: float | None = None
    interaction_history: tuple[str, ...] = ()
    elapsed: float | None = None


@dataclass(frozen=True)
class Gesture:
    kind: str = "missing"
    source: str = "missing"
    confidence: float | None = None
    duration: float | None = None
    amplitude: float | None = None
    sign: int = 0


@dataclass(frozen=True)
class Sample:
    context: Context
    gesture: Gesture
    target: Action
    session_id: str
    source_dataset: str
    label_quality: str
    timestamp: float
    user_id: str = ""
    app_id: str = ""


@dataclass(frozen=True)
class Snapshot:
    context: Context = field(default_factory=Context)
    window: int = 0
    process: int = 0
    focus_id: tuple[int, ...] = ()
    hover_id: tuple[int, ...] = ()
    app_id: str = ""
    point: tuple[int, int] = (0, 0)
    observed_at: float = 0.0
    epoch: int = 0


def normalize_context(data):
    def choice(name, allowed, default="unknown"):
        value = data.get(name)
        return value if value in allowed else default

    def tri(name):
        value = data.get(name)
        return value if isinstance(value, bool) else None

    caps = data.get("available_actions", ())
    hist = data.get("interaction_history", ())
    caps = caps if isinstance(caps, (list, tuple)) else ()
    hist = hist if isinstance(hist, (list, tuple)) else ()
    return Context(
        choice("application_category", CATEGORIES),
        choice("focused_element_type", ROLES),
        choice("hovered_element_type", ROLES),
        tuple(cap for cap in CAPABILITIES if cap in caps),
        choice("selection_state", SELECTIONS),
        choice("mode", MODES),
        tri("menu"), tri("dialog"), tri("enabled"), tri("password"),
        data.get("accessibility") is True,
        bounded(data.get("cursor_x")), bounded(data.get("cursor_y")),
        tuple(value for value in hist if isinstance(value, str) and value in Action._value2member_map_)[-5:],
        bounded(data.get("elapsed"), 0, 5),
    )


def normalize_gesture(data):
    source = data.get("source")
    if source not in GESTURE_SOURCES[1:]:
        return Gesture()
    kind = data.get("kind")
    sign = data.get("sign")
    return Gesture(kind if kind in GESTURES[1:] else "other", source,
                   bounded(data.get("confidence")), bounded(data.get("duration"), 0, 5),
                   bounded(data.get("amplitude"), 0, 5), sign if sign in (-1, 1) else 0)
