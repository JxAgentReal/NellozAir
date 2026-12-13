"""Validated per-letter calibration of the Meta band scores."""
import json
import math
from pathlib import Path


def load_profile(path):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    bias = profile.get("bias")
    if (profile.get("version") != 1 or profile.get("passed") is not True
            or not isinstance(bias, list) or len(bias) != 26
            or not all(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
                       for value in bias)):
        raise ValueError("Ungültiges Handschriftprofil")
    return tuple((i, value) for i, value in enumerate(bias) if value > 0)
