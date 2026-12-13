"""Compact lookup of contextual features produced offline by LiquidAI d1."""
import numpy as np

from .encoder import ACTIONS, WIDTH
from .schema import CATEGORIES, ROLES


START = len(CATEGORIES)
ROLE_COUNT = len(ROLES)
LAST_ACTION = WIDTH - 2 - len(ACTIONS)
ACTION_COUNT = len(ACTIONS) + 1
FEATURE_COUNT = 12


def keys(x):
    history = x[:, LAST_ACTION:WIDTH - 2]
    return np.column_stack((x[:, START:START + ROLE_COUNT].argmax(axis=1),
                            x[:, START + ROLE_COUNT:START + 2 * ROLE_COUNT].argmax(axis=1),
                            np.where(history.any(axis=1), history.argmax(axis=1) + 1, 0)))


class DecisionFeatures:
    def __init__(self, rows):
        if not isinstance(rows, list) or not 1 <= len(rows) <= ROLE_COUNT * ROLE_COUNT * ACTION_COUNT:
            raise ValueError("Invalid decision features")
        self.table = np.zeros((ROLE_COUNT, ROLE_COUNT, ACTION_COUNT, FEATURE_COUNT), dtype=np.float32)
        occupied = set()
        for focus, hover, action, vector in rows:
            key = focus, hover, action
            values = np.asarray(vector, dtype=np.float32)
            if (not all(type(i) is int and 0 <= i < limit for i, limit in zip(key, self.table.shape))
                    or key in occupied or values.shape != (FEATURE_COUNT,) or not np.isfinite(values).all()):
                raise ValueError("Invalid decision feature entry")
            occupied.add(key)
            self.table[key] = values
        # Back off from detailed context to recent action, then to the context
        # with no known accessibility state or previous action.
        for focus, hover, action in np.ndindex(self.table.shape[:3]):
            key = focus, hover, action
            if key not in occupied:
                options = ((focus, 0, action), (0, 0, action), (focus, hover, 0), (0, 0, 0))
                match = next((option for option in options if option in occupied), None)
                if match is not None:
                    self.table[key] = self.table[match]

    def append(self, x):
        focus, hover, action = keys(x).T
        return np.column_stack((x, self.table[focus, hover, action]))
