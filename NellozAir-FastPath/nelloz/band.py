"""Manage the existing WSL Bluetooth host and stream its JSON events."""

import json
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time


ROOT = Path(__file__).resolve().parents[1]
WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class BandError(RuntimeError):
    pass


def command(args, timeout=15, check=True):
    try:
        result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=timeout, creationflags=WINDOW, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BandError(f"{args[0]}: {exc}") from exc
    raw = result.stdout
    err = result.stderr
    def decode(data):
        encoding = "utf-16-le" if b"\x00" in data[:100] else "utf-8"
        return data.decode(encoding, errors="replace").strip()
    if check and result.returncode:
        raise BandError(decode(err) or decode(raw) or f"{args[0]}: Exit {result.returncode}")
    return result.returncode, decode(raw)


class Band:
    def __init__(self, distro, user, adapter=None, firmware=None, name=None, address=None,
                 *, repair_pairing=None, prepared=None, scan_seconds=None, report=None, trace=None):
        self.distro = distro
        self.user = user
        self.adapter = adapter
        self.firmware = firmware
        self.name = name
        self.address = address
        self.repair_pairing = repair_pairing
        self.prepared = prepared
        self.scan_seconds = scan_seconds
        self.report = report
        self.trace = trace
        self.command_lock = threading.Lock()
        self.keep = None
        self.bridge = None
        self.attached = None
        self.events = queue.Queue(maxsize=2048)
        self.stderr = []
        self.closed = threading.Event()
        self.overflow = threading.Event()

    def wsl(self, *args, root=False):
        prefix = ["wsl.exe", "-d", self.distro]
        if root or self.user:
            prefix += ["-u", "root" if root else self.user]
        return prefix + ["--exec", *args]

    def linux_path(self, path):
        return command(self.wsl("wslpath", "-a", "-u", str(Path(path).resolve())))[1]

    def __enter__(self):
        return self

    def prepare_wsl(self):
        if not shutil.which("wsl.exe"):
            raise BandError("WSL fehlt. Die BLE-Anbindung benötigt einen WSL-2-Host.")
        if self.adapter and not re.fullmatch(r"[a-fA-F0-9]{4}:[a-fA-F0-9]{4}", self.adapter):
            raise BandError("--usb erwartet VID:PID, etwa 8087:0037.")
        env = dict(os.environ, WSL_UTF8="1")
        if self.keep is None or self.keep.poll() is not None:
            self.keep = subprocess.Popen(self.wsl("cat", root=True), stdin=subprocess.PIPE,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         creationflags=WINDOW, env=env)
        firmware = self.linux_path(self.firmware) if self.firmware else ""
        if self.adapter:
            prepare = self.linux_path(ROOT / "bridge" / "prepare.sh")
            command(self.wsl("sh", prepare, firmware, root=True), timeout=30)
        bun = command(self.wsl("sh", "-lc",
            'command -v bun || for p in "$HOME/.bun/bin/bun" /opt/neuralband-bun/bun-linux-x64/bun; '
            'do if [ -x "$p" ]; then printf "%s\\n" "$p"; exit 0; fi; done'))[1]
        if not bun:
            raise BandError("Bun ist im gewählten WSL-Benutzerkonto nicht installiert.")
        return env, bun, self.linux_path(ROOT / "bridge" / "nelloz-band.ts")

    def prepare_host(self):
        if self.prepared is None:
            self.prepared = self.prepare_wsl()
        env, bun, _ = self.prepared
        if self.adapter:
            self.attach()
        # Keep retries in one WSL process so Windows launch latency does not
        # consume the controller's initialization window.
        wait_for_controller = (
            'for attempt in $(seq 1 32); do '
            'controllers=$(timeout 2 bluetoothctl list 2>/dev/null) && '
            'case "$controllers" in *Controller*) exit 0;; esac; '
            'sleep .25; done; exit 1'
        )
        result, _ = command(self.wsl("timeout", "16", "sh", "-c", wait_for_controller),
                            timeout=36, check=False)
        if result:
            raise BandError("WSL sieht keinen Bluetooth-Controller. --usb und ggf. --firmware angeben.")
        return env, bun

    def start(self, *, handwriting=False, emg=False, seconds=None, probe=False, direct=False):
        started = time.monotonic()
        env, bun = self.prepare_host()
        if self.report:
            self.report(f"Bluetooth-Adapter in WSL bereit nach {time.monotonic() - started:.1f} s.")
        args = [bun, self.prepared[2]]
        if self.repair_pairing:
            self.repair_pairing(self)
            args.append("--pair")
            if self.report:
                self.report(f"Kopplungsdienst bereit nach {time.monotonic() - started:.1f} s.")
        if self.scan_seconds is not None:
            args = ["env", f"KINESIS_DISCOVER={self.scan_seconds}", "KINESIS_DISCOVER_POLL_MS=150", *args,
                    f"--startup-seconds={self.scan_seconds + 22}"]
        elif self.repair_pairing:
            args = ["env", "KINESIS_DISCOVER=90", *args]
        if self.address:
            args.append("--address=" + self.address)
        if self.name:
            args.append("--name=" + self.name)
        if handwriting:
            args.append("--writing")
        if probe:
            args.append("--writing-now")
        if emg:
            args.append("--emg")
        if direct:
            args.append("--direct")
        if seconds:
            args.append(f"--seconds={seconds}")
        if self.trace:
            args.append("--fastpath-trace")
        self.bridge = subprocess.Popen(self.bridge_command(args), stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       encoding="utf-8", errors="replace", bufsize=1,
                                       creationflags=WINDOW, env=env)
        threading.Thread(target=self.read_events, daemon=True).start()
        threading.Thread(target=self.read_errors, daemon=True).start()
        if self.trace:
            threading.Thread(target=self.sync_clock, daemon=True).start()

    def bridge_command(self, args):
        return self.wsl(*args)

    def sync_clock(self):
        for i in range(10):
            self.trace.request_clock(self.send)
            if self.closed.wait(.08):
                return
        while not self.closed.wait(.75):
            self.trace.request_clock(self.send)

    def attach(self):
        if not shutil.which("usbipd.exe"):
            raise BandError("usbipd-win fehlt.")
        listing = command(["usbipd.exe", "list"])[1]
        matching = [line for line in listing.splitlines() if
                    re.match(r"^\s*\d+-\d+\s+" + re.escape(self.adapter) + r"\b", line, re.I)]
        if len(matching) != 1:
            raise BandError("USB-Adapter fehlt oder die VID:PID ist nicht eindeutig.")
        line = matching[0]
        busid = line.split()[0]
        if line.rstrip().endswith("Attached"):
            return
        if line.rstrip().endswith("Not shared"):
            raise BandError(f"Adapter einmal als Administrator freigeben: usbipd bind --busid {busid}")
        command(["usbipd.exe", "attach", "--wsl", self.distro, "--busid", busid], timeout=35)
        self.attached = busid

    def read_errors(self):
        for line in self.bridge.stderr:
            self.stderr.append(line.strip())
            self.stderr[:] = self.stderr[-6:]

    def read_events(self):
        trace = self.trace
        try:
            for line in self.bridge.stdout:
                windows_rx = time.perf_counter_ns() if trace else None
                try:
                    event = json.loads(line)
                except ValueError:
                    if trace:
                        trace.errors["invalid_json"] += 1
                    continue
                if trace and event.get("type") == "_fastpath_clock":
                    trace.response_clock(event, windows_rx)
                    continue
                received = time.monotonic()
                if trace and "_fastpath" in event:
                    event["_fastpath"].update(windows_rx=windows_rx, enqueue=time.perf_counter_ns())
                try:
                    self.events.put_nowait((received, event))
                except queue.Full:
                    if trace:
                        trace.errors["queue_overflow"] += 1
                    self.overflow.set()
                    break
        finally:
            self.closed.set()

    def send(self, command_text):
        if self.bridge is not None and self.bridge.poll() is None:
            try:
                with self.command_lock:
                    self.bridge.stdin.write(command_text + "\n")
                    self.bridge.stdin.flush()
            except (OSError, ValueError):
                pass

    def receive(self, timeout=0.02):
        if self.overflow.is_set():
            raise BandError("Der Signalpuffer ist übergelaufen.")
        try:
            item = self.events.get(timeout=timeout)
            if self.trace and "_fastpath" in item[1]:
                item[1]["_fastpath"]["dequeue"] = time.perf_counter_ns()
            return item
        except queue.Empty:
            if self.closed.is_set():
                raise EOFError
            return None

    def __exit__(self, *exc):
        try:
            if self.bridge is not None:
                self.send("stop")
                try:
                    self.bridge.wait(6)
                except subprocess.TimeoutExpired:
                    self.bridge.terminate()
                    self.bridge.wait(5)
        finally:
            try:
                if self.attached is not None:
                    command(["usbipd.exe", "detach", "--busid", self.attached], timeout=12)
            finally:
                if self.keep is not None:
                    self.keep.stdin.close()
                    try:
                        self.keep.wait(3)
                    except subprocess.TimeoutExpired:
                        self.keep.terminate()
