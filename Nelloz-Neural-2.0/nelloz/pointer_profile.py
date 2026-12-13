"""Translate wrist orientation deltas into calibrated screen directions."""

import math
from dataclasses import dataclass, field
from statistics import median


def _unit_vector(values):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError("Das Zeigerprofil braucht zwei Werte pro Richtung.")
    if not all(type(value) in (float, int) and -360 <= value <= 360 for value in values):
        raise ValueError("Das Zeigerprofil enthält ungültige Richtungswerte.")
    length = math.hypot(*values)
    if length < 1e-6:
        raise ValueError("Das Zeigerprofil enthält keine brauchbare Richtung.")
    x, y = values
    return x / length, y / length


@dataclass(frozen=True)
class PointerProfile:
    """The two unit directions observed in the band data when moving right and down."""

    right: tuple[float, float] = (-1.0, 0.0)
    down: tuple[float, float] = (0.0, -1.0)
    _matrix: tuple[float, float, float, float] = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        right = _unit_vector(self.right)
        down = _unit_vector(self.down)
        rx, ry = right
        dx, dy = down
        determinant = rx * dy - ry * dx
        if abs(determinant) < .75:
            raise ValueError("Rechts und unten lagen zu dicht auf einer Linie. Wiederhole die Bewegungen einzeln.")
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "down", down)
        # Solve for signed amounts along the measured axes, including when those
        # axes are oblique. Unit columns preserve the configured pixel gain.
        object.__setattr__(self, "_matrix", (
            dy / determinant, -dx / determinant, -ry / determinant, rx / determinant,
        ))

    def map_steps(self, azimuth, elevation):
        """Return angular steps with screen right and down as positive."""
        xx, xy, yx, yy = self._matrix
        return xx * azimuth + xy * elevation, yx * azimuth + yy * elevation

    def to_dict(self):
        return {"version": 1, "right": list(self.right), "down": list(self.down)}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("Das Format des Zeigerprofils wird nicht unterstützt.")
        return cls(data.get("right"), data.get("down"))


def _stable_pose(samples, name):
    # The optional third value is palm roll and has no bearing on the pointer.
    poses = [(sample[0], sample[1]) for sample in samples
             if len(sample) >= 2 and math.isfinite(sample[0]) and math.isfinite(sample[1])]
    if len(poses) < 12:
        raise ValueError(f"Zu wenige Banddaten für die Position {name!r}.")

    radians = [math.radians(azimuth) for azimuth, _ in poses]
    center = math.degrees(math.atan2(math.fsum(map(math.sin, radians)), math.fsum(map(math.cos, radians))))
    azimuths = [math.remainder(azimuth - center, 360) for azimuth, _ in poses]
    azimuth = median(azimuths)
    elevation = median(up for _, up in poses)
    if abs(elevation) > 60:
        raise ValueError(f"Halte den Unterarm für die Position {name!r} näher an der Waagerechten.")
    deviations = sorted(math.hypot(x - azimuth, up - elevation) for x, (_, up) in zip(azimuths, poses))
    if deviations[math.ceil(.9 * len(deviations)) - 1] > 2.2:
        raise ValueError(f"Halte den Unterarm in der Position {name!r} einen Moment ruhig.")
    return math.remainder(center + azimuth, 360), elevation


def _direction(origin, endpoint, name):
    delta = (math.remainder(endpoint[0] - origin[0], 360), endpoint[1] - origin[1])
    if not 7 <= math.hypot(*delta) <= 42:
        raise ValueError(f"Bewege den Unterarm aus der Ausgangsstellung etwa 15 Grad nach {name}.")
    return delta


def fit_pointer_profile(neutral, right, down, *, down_origin=None):
    """Fit directions from stationary poses at rest and at the two stroke endpoints."""
    origin = _stable_pose(neutral, "Ausgangsstellung")
    right_end = _stable_pose(right, "rechts")
    if down_origin is not None:
        down_start = _stable_pose(down_origin, "Ausgangsstellung vor unten")
    else:
        down_start = origin
    down_end = _stable_pose(down, "unten")
    return PointerProfile(_direction(origin, right_end, "rechts"), _direction(down_start, down_end, "unten"))
