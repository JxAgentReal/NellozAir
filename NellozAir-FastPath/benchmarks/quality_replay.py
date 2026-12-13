"""Compare deterministic Windows-control output with an uninstrumented checkout."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


class Output:
    def __init__(self):
        self.events = []

    def move(self, dx, dy):
        self.events.append(("move", dx, dy))

    def click(self, side):
        self.events.append(("click", side))

    def button(self, side, down):
        self.events.append(("button", side, down))

    def scroll(self, steps):
        self.events.append(("wheel", steps))

    def enter(self):
        self.events.append(("enter",))


def replay(source):
    sys.path.insert(0, str(source.resolve()))
    from nelloz.controls import Contacts, Pointer

    def motion(stamp, pitch=0, yaw=0):
        p, z = (math.radians(angle) / 2 for angle in (pitch, yaw))
        cp, sp, cz, sz = math.cos(p), math.sin(p), math.cos(z), math.sin(z)
        return stamp, {"type": "orientation", "at": round(stamp * 1e6),
                       "values": [cz * cp, cz * sp, sz * sp, sz * cp]}

    def gesture(stamp, finger, derived):
        return stamp, {"type": "gesture", "finger": finger, "derived": derived}

    def pinched(first, second, poses):
        return [motion(0), gesture(.01, first, "buttonPress"), gesture(.02, second, "buttonPress"),
                *poses, gesture(.19, first, "buttonRelease"), gesture(.195, second, "buttonRelease")]

    reverse = math.radians(142) / 2
    traces = {
        "wheel_up": pinched("index", "middle", [motion(.045, 1.6), motion(.072, 3.8), motion(.093, 4.6)]),
        "wheel_down": pinched("middle", "index", [motion(.08, -1.3), motion(.128, -1.7), motion(.176, -1.7)]),
        "right_click": [(0., {"type": "orientation", "at": 0,
                              "values": [math.cos(reverse), 0., math.sin(reverse), 0.]}),
                        gesture(.01, "index", "buttonPress"), gesture(.13, "index", "singleTap")],
        "left_click": [motion(0), gesture(.02, "index", "buttonPress"), gesture(.1, "index", "buttonRelease")],
        "pointer": [motion(i / 120, i / 20, i / 10) for i in range(120)],
        "three_finger_abort": pinched("index", "middle", [motion(.085, 5), motion(.106)]),
    }
    results = {}
    for name, samples in traces.items():
        out = Output()
        controls = Contacts(out, Pointer(out))
        for stamp, event in samples:
            controls.tick(stamp)
            if event["type"] == "gesture":
                controls.gesture(event, stamp)
            else:
                controls.motion(event, stamp)
        controls.tick(1.0)
        results[name] = out.events
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.source:
        print(json.dumps(replay(args.source), separators=(",", ":")))
        return
    if args.reference is None:
        parser.error("--reference is required")
    previous = json.loads(subprocess.check_output(
        [sys.executable, "-B", __file__, "--source", str(args.reference.resolve())], text=True,
    ))
    current = json.loads(json.dumps(replay(ROOT)))
    if current != previous or not all(current[name] for name in ("wheel_up", "wheel_down", "right_click",
                                                                "left_click", "pointer")):
        raise SystemExit(f"Quality replay failed: { {name: len(row) for name, row in current.items()} }")
    print(json.dumps({name: len(row) for name, row in current.items()}, sort_keys=True))


if __name__ == "__main__":
    main()
