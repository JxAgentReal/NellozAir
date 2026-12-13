"""Read labeled windows from the locally configured Meta Neural Band recorder."""

from bisect import bisect_left
from collections import deque
import json
from pathlib import Path
import shutil
from statistics import median_low
import subprocess
from threading import Lock
from time import time
from uuid import uuid4

from studio_model import BAND_HZ, BAND_PROFILE, integer, require

PERIOD_US = 1_000_000 / BAND_HZ
FRAME_SAMPLES = 16
PROFILE = {"source": BAND_PROFILE, "synthetic": False, "sample_hz": BAND_HZ,
           "channels": [f"CH{i}" for i in range(1, 9)]}


class BandRecorder:
    def __init__(self, launcher, capture_dir):
        self.launcher = launcher.resolve(strict=True)
        self.directory = capture_dir
        self.powershell = shutil.which("pwsh.exe") or shutil.which("powershell.exe")
        require(self.powershell, "PowerShell für den lokalen Bandrecorder fehlt.")
        require(self.launcher.parent == capture_dir.resolve(), "Bandrecorder und Aufnahmeordner müssen zusammenliegen.")
        self.lock = Lock()
        self.process = None
        self.stop_file = None
        self.log_file = None

    def start(self):
        with self.lock:
            require(self.process is None or self.process.poll() is not None, "Die Bandaufnahme läuft bereits.")
            name = f"nelloz-capture-{uuid4().hex}.jsonl"
            self.stop_file = self.directory / (name + ".stop")
            self.log_file = self.directory / (name + ".log")
            with self.log_file.open("xb") as log:
                self.process = subprocess.Popen(
                    [self.powershell, "-NoProfile", "-File", str(self.launcher), "-CaptureName", name],
                    cwd=self.directory, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def status(self):
        with self.lock:
            code = self.process.poll() if self.process else None
            running = code is None and self.process is not None
            stage = "adapter" if running else "idle"
            tail = ""
            if self.log_file:
                try:
                    with self.log_file.open("rb") as stream:
                        stream.seek(max(0, self.log_file.stat().st_size - 8192))
                        tail = stream.read().decode("utf-8", errors="replace")
                except OSError:
                    pass
            if code not in (0, None):
                stage = ("not-found" if "isn't connected or advertising" in tail else
                         "connection" if "Connecting to Meta Band" in tail else "adapter-error")
            elif running:
                for needle, known in (
                    ("First live sEMG frame received.", "recording"),
                    ("Connecting to Meta Band", "connecting"),
                    ("The sEMG client is waiting for the band.", "searching"),
                ):
                    if needle in tail:
                        stage = known
                        break
            return {"recorder": running, "recorder_error": code not in (0, None), "recorder_stage": stage}

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.stop_file.touch(exist_ok=True)


class BandCapture:
    def __init__(self, path):
        self.path = Path(path)
        self.file_id = None
        self.offset = 0
        self.frames = deque(maxlen=4096)
        self.lock = Lock()

    def refresh(self):
        newest = max(self.path.glob("nelloz-capture-*.samples.jsonl"),
                     key=lambda path: path.stat().st_mtime_ns, default=None)
        if newest is None:
            return False
        with newest.open("rb") as stream:
            stat = newest.stat()
            file_id = (newest, stat.st_ino)
            if self.file_id != file_id or stat.st_size < self.offset:
                self.frames.clear()
                self.offset = 0
                self.file_id = file_id
            # The caller only needs recent windows. Skip old content on entry mid-capture.
            if stat.st_size - self.offset > 5_000_000:
                self.frames.clear()
                stream.seek(stat.st_size - 5_000_000)
                stream.readline()
                self.offset = stream.tell()
            stream.seek(self.offset)
            while line := stream.readline(4096):
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                raw = json.loads(line)
                frame = (raw["sequence"], raw["band_timestamp_us"], raw["host_received_unix_ms"], raw["samples"])
                sequence, timestamp, arrival, samples = frame
                require(all(type(item) is int and item >= 0 for item in frame[:3])
                        and isinstance(samples, list) and len(samples) == FRAME_SAMPLES
                        and all(isinstance(row, list) and len(row) == len(PROFILE["channels"])
                                and all(type(value) is int and 0 <= value <= 65535 for value in row)
                                for row in samples),
                        "Der Bandrecorder lieferte ein ungültiges Datenpaket.")
                if self.frames:
                    previous_sequence, previous_timestamp, _, _ = self.frames[-1]
                    if sequence <= previous_sequence or timestamp <= previous_timestamp:
                        self.frames.clear()
                self.frames.append((sequence, timestamp, arrival, samples))
        return True

    def status(self):
        with self.lock:
            self.refresh()
            age_ms = round(time() * 1000) - self.frames[-1][2] if self.frames else None
            return {"profile": PROFILE, "live": age_ms is not None and -25 <= age_ms < 1800}

    def snapshot(self):
        with self.lock:
            self.refresh()
            return list(self.frames)

    def labeled_window(self, host_ms, count):
        with self.lock:
            self.refresh()
            require(self.file_id is not None, "Die Bandaufnahme fehlt.")
            samples, timing = self.slice(self.frames, host_ms, count, timing=True)
            session = self.file_id[0].name.removesuffix(".samples.jsonl")
        return samples, {"capture_session": session, **timing}

    def window(self, host_ms):
        samples = self.slice(self.snapshot(), host_ms, BAND_HZ // 2)
        return {"v": 1, "profile": PROFILE, "start_ms": host_ms, "samples": samples}

    @staticmethod
    def slice(frames, host_ms, count, *, timing=False):
        host_ms = integer(host_ms, 1, 8_000_000_000_000, "Ungültige Zeitmarke.")
        end_ms = host_ms + max(1500, count * 1000 / BAND_HZ + 200)
        near = [frame for frame in frames if host_ms - 1500 <= frame[2] <= end_ms]
        require(len(near) >= 64, "Kein vollständiges Band-Messfenster an dieser Zeitmarke.")
        offsets = sorted(frame[2] * 1000 - frame[1] for frame in near)
        # Host arrival includes BLE latency. Estimate using the faster end of nearby arrivals.
        offset_us = median_low(offsets[:max(1, len(offsets) // 5)])
        target_us = host_ms * 1000 - offset_us
        timestamps = [frame[1] for frame in near]
        index = max(0, bisect_left(timestamps, target_us) - 1)
        selected = []
        first_us = None
        first_seq = None
        previous_seq = -1
        previous_clock = None
        for seq, clock_us, _, samples in near[index:]:
            if first_us is not None:
                require(seq == previous_seq + 1 and abs(clock_us - previous_clock - FRAME_SAMPLES * PERIOD_US) < 2500,
                        "Paketlücke im Messfenster. Versuch wiederholen.")
            for i, row in enumerate(samples):
                sample_us = clock_us + i * PERIOD_US
                if sample_us < target_us:
                    continue
                if first_us is None:
                    first_us = sample_us
                    first_seq = seq
                    require(first_us - target_us < PERIOD_US * 2, "Messbeginn fehlt. Versuch wiederholen.")
                selected.append(row)
                if len(selected) == count:
                    if timing:
                        return selected, {"first_sequence": first_seq, "last_sequence": seq,
                                          "first_sample_band_us": round(first_us),
                                          "last_sample_band_us": round(sample_us),
                                          "clock_offset_us": offset_us}
                    return selected
            previous_seq, previous_clock = seq, clock_us
        raise ValueError("Das Band hat noch kein vollständiges Messfenster geliefert.")
