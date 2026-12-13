from .schema import Action, CAPABILITIES, CATEGORIES, GESTURES, GESTURE_SOURCES, MODES, ROLES, SELECTIONS


ACTIONS = tuple(action.value for action in Action)


def one(value, vocabulary):
    return [float(value == item) for item in vocabulary]


def numeric(value, scale=1):
    return [0., 0.] if value is None else [value / scale, 1.]


def encode(context, gesture):
    # Use only state observable before the requested action.
    semantic = (
        one(context.application_category, CATEGORIES) + one(context.focused_element_type, ROLES)
        + one(context.hovered_element_type, ROLES) + [float(cap in context.available_actions) for cap in CAPABILITIES]
        + one(context.selection_state, SELECTIONS) + one(context.mode, MODES)
        + [float(context.accessibility)] + numeric(context.menu) + numeric(context.dialog)
        + numeric(context.enabled) + numeric(context.password)
        + numeric(context.cursor_x) + numeric(context.cursor_y)
    )
    signal = (
        one(gesture.kind, GESTURES) + one(gesture.source, GESTURE_SOURCES)
        + numeric(gesture.confidence) + numeric(gesture.duration, 5)
        + numeric(gesture.amplitude, 5) + [float(gesture.sign)]
    )
    history = [*context.interaction_history[-5:]]
    history = [None] * (5 - len(history)) + history
    temporal = [value for action in history for value in one(action, ACTIONS)] + numeric(context.elapsed, 5)
    return semantic + signal + temporal


from .schema import Context, Gesture

SIGNAL_WIDTH = len(GESTURES) + len(GESTURE_SOURCES) + 7
HISTORY_WIDTH = len(ACTIONS) * 5 + 2
WIDTH = len(encode(Context(), Gesture()))
CONTEXT_WIDTH = WIDTH - SIGNAL_WIDTH - HISTORY_WIDTH
SCHEMA_VERSION = 1
