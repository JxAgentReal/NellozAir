import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
import threading


class MotionTrace:
    """Records only labelled angular samples after the operator enables a phase."""
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("x", encoding="utf-8", newline="\n")
        self.phase = None
        self.buffer = Queue(2048)
        self.done = threading.Event()
        self.lost = 0
        self.error = None
        self.thread = threading.Thread(target=self.write, name="Nelloz-motion-trace", daemon=True)
        self.thread.start()

    def next_phase(self):
        self.phase = {None: "rest", "rest": "move", "move": None}[self.phase]
        return self.phase

    def feed(self, event):
        kind = event.get("type")
        if self.phase is None or self.error or kind not in {"orientation", "gyro"}:
            return
        stamp = event.get("at")
        values = event.get("values")
        if (not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                or not isinstance(values, (tuple, list)) or len(values) != (4 if kind == "orientation" else 3)
                or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)):
            return
        try:
            self.buffer.put_nowait({"phase": self.phase, "type": kind, "at": stamp, "values": values})
        except Full:
            self.lost += 1

    def write(self):
        try:
            with self.file:
                while not self.done.is_set() or not self.buffer.empty():
                    try:
                        row = self.buffer.get(timeout=.1)
                    except Empty:
                        continue
                    self.file.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        except (OSError, ValueError) as error:
            self.error = str(error)

    def close(self):
        self.done.set()
        self.thread.join(1)
