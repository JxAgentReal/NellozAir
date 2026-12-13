import json
import math
import time

import numpy as np
import psutil

from .encoder import encode
from .model import Model
from .neural import ExperimentalMotion
from .schema import Gesture


def percentiles(values):
    return {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)} if values else {}


def benchmark_live(model_path, count=40):
    """Measure live UIA and model latency without sending input to Windows."""
    from .windows_context import WindowsContext
    process = psutil.Process()
    model = Model.load(model_path)
    window = WindowsContext()
    try:
        window.inspect()
        rss = process.memory_info().rss / 1024**2
        begin = time.perf_counter_ns()
        cpu0 = process.cpu_times()
        capture, predict, total = [], [], []
        resolved = 0
        for _ in range(count):
            start = time.perf_counter_ns()
            state = window.inspect(timeout=.4)
            end = time.perf_counter_ns()
            model.probabilities([encode(state.context, Gesture())])
            final = time.perf_counter_ns()
            resolved += int(state.context.accessibility)
            capture.append((end - start) / 1e6)
            predict.append((final - end) / 1e6)
            total.append((final - start) / 1e6)
        cpu1 = process.cpu_times()
        cpu = cpu1.user + cpu1.system - cpu0.user - cpu0.system
        return {"calls": count, "accessible_snapshots": resolved, "hooks_available": getattr(window, "hooks_available", False),
                "ui_capture_ms": percentiles(capture), "encode_model_ms": percentiles(predict),
                "software_pipeline_ms": percentiles(total), "process_rss_mib": rss,
                "burst_cpu_percent_of_one_core": 100 * cpu / ((time.perf_counter_ns() - begin) / 1e9),
                "hardware_and_input_end_to_end_ms": None}
    finally:
        window.close()


def compare_motion(path, gain=32):
    """Replay a user-labelled band trace through the unchanged and optional pointer modes."""
    from ..controls import Pointer, forearm_angles

    class Sink:
        def __init__(self):
            self.moves = []

        def move(self, dx, dy):
            self.moves.append((dx, dy))

    rows = []
    with open(path, encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row.get("phase") in {"rest", "move"} and row.get("type") in {"gyro", "orientation"}:
                rows.append(row)
    if not rows:
        raise ValueError("Keine beschrifteten Ruhe- und Bewegungsdaten vorhanden.")

    def replay(filter_):
        sink = Sink()
        pointer = Pointer(sink, gain, motion_filter=filter_)
        phases = {name: {"frames": 0, "events": 0, "pixels": 0., "latency": []} for name in ("rest", "move")}
        prior = None
        for row in rows:
            phase, stamp = row["phase"], row["at"]
            if phase != prior:
                pointer.reset()
                prior = phase
            now = stamp / 1e6
            if row["type"] == "gyro":
                pointer.speed(row["values"], now, stamp=stamp)
                continue
            angles = forearm_angles(row["values"])
            if angles is None:
                continue
            state = phases[phase]
            state["frames"] += 1
            n = len(sink.moves)
            t = time.perf_counter_ns()
            pointer.aim(angles, stamp, now)
            state["latency"].append((time.perf_counter_ns() - t) / 1e6)
            for dx, dy in sink.moves[n:]:
                state["events"] += 1
                state["pixels"] += math.hypot(dx, dy)
        return {key: {**value, "latency": percentiles(value["latency"])} for key, value in phases.items()}

    return {"standard": replay(None), "experimental": replay(ExperimentalMotion()), "target_accuracy": None}
