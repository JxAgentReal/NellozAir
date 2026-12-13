"""Opt-in timing records for the WSL bridge and Windows input path."""
from bisect import bisect_right
from collections import Counter, defaultdict
from contextvars import ContextVar
import json
import math
from pathlib import Path
from statistics import median
from threading import Lock
from time import perf_counter_ns


active_trace = ContextVar("nelloz_fastpath_trace", default=None)


def summary(values):
    if not values:
        return None
    ordered = sorted(values)
    n = len(ordered)
    return {"count": n, "median": median(ordered) / 1e6,
            "p95": ordered[math.ceil(.95 * n) - 1] / 1e6,
            "p99": ordered[math.ceil(.99 * n) - 1] / 1e6, "max": ordered[-1] / 1e6}


def clock_sample(t0, t1, t2, t3):
    """Bounds on Windows minus WSL monotonic time from a round trip."""
    low, high = t0 - t1, t3 - t2
    if t0 > t3 or t1 > t2 or high < low:
        return None
    return (t1 + t2) // 2, (low + high) // 2, (high - low + 1) // 2


class ClockMap:
    def __init__(self, samples):
        windows = {}
        for sample in sorted(samples):
            slot = sample[0] // 2_000_000_000
            if slot not in windows or sample[2] < windows[slot][2]:
                windows[slot] = sample
        self.anchors = sorted(windows.values())
        self.times = [x[0] for x in self.anchors]

    def translate(self, wsltime):
        if not self.anchors:
            return None
        i = bisect_right(self.times, wsltime)
        if i in (0, len(self.times)):
            _, offset, uncertainty = self.anchors[0 if i == 0 else -1]
        else:
            t0, a, ra = self.anchors[i - 1]
            t1, b, rb = self.anchors[i]
            offset = a + (b - a) * (wsltime - t0) // (t1 - t0)
            uncertainty = max(ra, rb) + abs(b - a)
        return wsltime + offset, uncertainty


class Trace:
    def __init__(self, output, capacity=200_000):
        self.output = Path(output)
        self.capacity = capacity
        self.rows = []
        self.unattributed = []
        self.omitted_events = self.omitted_calls = 0
        self.current = None
        self.clock_probes = []
        self.pending = {}
        self.clock_id = 0
        self.clock_lock = Lock()
        self.errors = Counter()

    def request_clock(self, send):
        with self.clock_lock:
            self.clock_id += 1
            probe_id = self.clock_id
            self.pending[probe_id] = perf_counter_ns()
            if len(self.pending) > 128:
                self.pending.pop(next(iter(self.pending)), None)
        send(f"fastpath-clock {probe_id}")

    def response_clock(self, event, received):
        with self.clock_lock:
            sent = self.pending.pop(event["id"], None)
            if sent is not None:
                sample = clock_sample(sent, event["received"], event["sent"], received)
                if sample:
                    self.clock_probes.append(sample)

    def start_event(self, event):
        timing = event.pop("_fastpath", None)
        if timing is None:
            return
        if len(self.rows) >= self.capacity:
            self.omitted_events += 1
            return
        timing["kind"] = event["type"]
        timing["process_start"] = perf_counter_ns()
        self.current = timing

    def end_event(self):
        if self.current is not None:
            self.current["process_end"] = perf_counter_ns()
            self.rows.append(self.current)
            self.current = None

    def native(self, api, start, end, requested, sent):
        row = (api, start, end, requested, sent)
        if self.current is not None:
            self.current.setdefault("native", []).append(row)
        elif len(self.unattributed) < self.capacity:
            self.unattributed.append(row)
        else:
            self.omitted_calls += 1

    def report(self):
        with self.clock_lock:
            probes = list(self.clock_probes)
        clock = ClockMap(probes)
        intervals = defaultdict(list)
        by_kind = Counter()
        packets = set()
        native_results = Counter()
        impossible_pipe = 0
        cross_uncertainty = []

        def append(name, value):
            intervals[name].append(value)

        for row in self.rows:
            by_kind[row["kind"]] += 1
            if row["packet"] not in packets:
                append("l2cap_worker_to_bridge", row["dispatch"] - row["rx"])
                if "decryptEnd" in row:
                    append("crypto_and_record_assembly", row["decryptEnd"] - row["decryptStart"])
                if "cryptoNs" in row:
                    append("authenticated_decryption", row["cryptoNs"])
                packets.add(row["packet"])
            if "decoded" in row:
                append("frame_and_event_decode", row["decoded"] - row["decryptEnd"])
                append("decoded_to_bridge_emit", row["emit"] - row["decoded"])
            append("bridge_payload_conversion", row["payloadReady"] - row["bridgeStart"])
            append("bridge_json_serialization", row["emit"] - row["payloadReady"])
            append("windows_json_decode", row["enqueue"] - row["windows_rx"])
            append("windows_queue", row["dequeue"] - row["enqueue"])
            append("windows_event_handler", row["process_end"] - row["process_start"])
            translated = clock.translate(row["emit"])
            if translated is not None:
                host_emit, uncertainty = translated
                transit = row["windows_rx"] - host_emit
                cross_uncertainty.append(uncertainty)
                impossible_pipe += transit < -uncertainty
                append("bridge_emit_to_windows_line", transit)
            reception = clock.translate(row["rx"])
            for api, start, end, requested, sent in row.get("native", ()):
                native_results[f"{api}_requested"] += requested
                native_results[f"{api}_sent"] += sent
                append(f"handler_to_{api}", start - row["process_start"])
                append(f"native_{api}", end - start)
                if reception is not None:
                    append(f"l2cap_to_{api}_return", end - reception[0])

        for api, start, end, requested, sent in self.unattributed:
            native_results[f"unattributed_{api}_requested"] += requested
            native_results[f"unattributed_{api}_sent"] += sent
            append(f"unattributed_{api}", end - start)
        return {"units": "ms", "events_by_type": dict(by_kind), "packets_with_emitted_events": len(packets),
                "native_results": dict(native_results), "recording_errors": dict(self.errors),
                "omitted_events": self.omitted_events, "omitted_unattributed_calls": self.omitted_calls,
                "clock": {"probes": len(probes), "anchors": len(clock.anchors),
                          "cross_clock_uncertainty": summary(cross_uncertainty),
                          "pipe_samples_outside_bound": impossible_pipe},
                "stages": {name: summary(values) for name, values in sorted(intervals.items())}}

    def save(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_name(self.output.name + ".tmp")
        temporary.write_text(json.dumps(self.report(), indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.output)
