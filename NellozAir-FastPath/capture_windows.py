"""Temporarily hand the adapter to FastPath and restore the installed task."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes
from ctypes import wintypes
from importlib.util import find_spec
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from threading import Event
import time

local_packages = Path(__file__).resolve().parent / ".deps"
if local_packages.is_dir():
    sys.path.append(str(local_packages))

from nelloz.band import Band, command
from nelloz.cli import run
from nelloz.dictation import MODEL_DIR as STT_DIR
from nelloz.fastpath import Trace
from nelloz.fist import default_fist_profile


TASK = "NellozAir - InstantConnect"
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def task_state():
    result = task_command(f"(Get-ScheduledTask -TaskName '{TASK}' -ErrorAction Stop).State.ToString()")
    return result.stdout.strip()


def task_command(code):
    return subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", code],
        capture_output=True, text=True, timeout=8, creationflags=HIDDEN, check=True,
    )


class StopLease:
    """Exclusive file creation with Windows kernel cleanup on process exit."""

    def __init__(self, path):
        self.path = path
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                             wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        self.kernel.CreateFileW.restype = wintypes.HANDLE
        self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = None

    def __enter__(self):
        # GENERIC_WRITE | DELETE, SHARED_READ/WRITE/DELETE, CREATE_NEW,
        # FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY.
        handle = self.kernel.CreateFileW(str(self.path), 0x40010000, 7, None, 1, 0x04000100, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        self.handle = handle
        return self

    def __exit__(self, *_):
        self.kernel.CloseHandle(self.handle)
        self.handle = None


def restore(marker):
    # The pipe also closes when Windows terminates the capture process.
    sys.stdin.buffer.read(1)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if marker.exists():
            time.sleep(.2)
            continue
        try:
            state = task_state()
            if state == "Ready":
                task_command(f"Start-ScheduledTask -TaskName '{TASK}' -ErrorAction Stop")
                return 0
        except (OSError, subprocess.SubprocessError):
            pass
        time.sleep(.5)
    return 0


class CaptureBand(Band):
    live_since = None
    reset_adapter = False
    windows_handoff = False
    studio_handoff = False
    bluez_studio = False

    def bridge_command(self, args):
        helper = self.linux_path(Path(__file__).parent / "bridge/src/connectable-launch.py")
        if self.reset_adapter:
            command(self.wsl("/usr/bin/python3", helper, "--reset-usb", self.adapter, root=True), timeout=12)
            print("Übernommener Bluetooth-Adapter neu gestartet. Gespeicherte Kopplung wird verwendet.", flush=True)
        launch = ["/usr/bin/python3", helper, self.user, *args]
        if self.windows_handoff:
            launch[:0] = ["/usr/bin/env", "FASTPATH_V1_HANDOFF=1"]
        if self.studio_handoff:
            launch.insert(2, "FASTPATH_STUDIO_HANDOFF=1")
        if self.bluez_studio:
            launch[:0] = ["/usr/bin/env", "FASTPATH_BLUEZ_STUDIO=1"]
        return self.wsl(*launch, root=True)

    def receive(self, timeout=.02):
        item = super().receive(timeout)
        if item and item[1]["type"] == "orientation" and self.live_since is None:
            self.live_since = time.monotonic()
            print("FastPath misst jetzt Live-Daten.", flush=True)
        return item


def copy_profiles(source, scratch):
    for name in ("faustprofil.json", "zeigerprofil.json", "scrollprofil.json", "spielbelegung.json"):
        profile = source / name
        if profile.is_file():
            shutil.copyfile(profile, scratch / name)


def wait_on_windows(name, seconds=65):
    from nelloz.autoconnect import scan
    from bleak.exc import BleakError

    cancel = Event()
    deadline = time.monotonic() + seconds

    def expired():
        return cancel.is_set() or time.monotonic() >= deadline

    def find():
        while not expired():
            try:
                return scan(name[-4:], -65, expired,
                            lambda: print("FastPath: Windows-Bandsuche bereit. Jetzt die Bandtaste kurz drücken.", flush=True),
                            lambda dbm: print(f"FastPath: Bandsignal in Reichweite ({dbm} dBm).", flush=True))
            except BleakError as error:
                # The adapter can take a moment to return to WinRT after USB/IP detach.
                if "No Bluetooth adapter found" not in str(error):
                    raise
                cancel.wait(.3)
        return None

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="nelloz-fastpath-ble") as executor:
        try:
            result = executor.submit(find).result()
        finally:
            cancel.set()
    if result is None:
        raise RuntimeError("Windows hat kein verbindungsbereites Band in Reichweite erkannt.")
    print("FastPath: Windows hat ein verbindungsbereites Band erkannt. Adapter wird an WSL übergeben.", flush=True)


def studio_present(path):
    try:
        return time.time() - path.stat().st_mtime < 18
    except FileNotFoundError:
        return False


def request_shared_stream(args):
    """Lease only the output mode. The scheduled job remains the sole Bluetooth owner."""
    root = args.studio_dir.resolve()
    presence = args.studio_presence.resolve()
    if presence.parent != root or not re.fullmatch(r"\.studio-[a-f0-9]{32}", presence.name):
        raise ValueError("Ungültige Studio-Sitzung.")
    if not studio_present(presence):
        return
    state = task_state()
    if state == "Ready":
        task_command(f"Start-ScheduledTask -TaskName '{TASK}' -ErrorAction Stop")
    elif state != "Running":
        raise RuntimeError(f"BlueZ-Hintergrunddienst ist {state}.")
    lease = root / (".share-" + presence.name[8:])
    print("BlueZ sucht. Warte auf die gemeinsame Bandverbindung.",flush=True)
    started = time.time()
    live = False
    last_seen = started
    try:
        while studio_present(presence):
            lease.touch()
            latest = max((p.stat().st_mtime for p in root.glob("nelloz-capture-*.samples.jsonl")),
                         default=0)
            if latest > started and time.time() - latest < 1:
                last_seen = time.time()
                if not live:
                    print("Studio: Live-EMG verfügbar.",flush=True)
                    live = True
            elif live and time.time()-last_seen > 3:
                live = False
                print("BlueZ versucht es erneut: Warte auf den Datenstrom.",flush=True)
            time.sleep(.45)
    finally:
        lease.unlink(missing_ok=True)


def capture_bluez_studio(args):
    from nelloz.studio_capture import capture as capture_studio

    def present():
        return studio_present(args.studio_presence)

    with Band(args.distro, args.user, args.usb, args.firmware, scan_seconds=45) as host:
        host.prepare_host()
        while present():
            with CaptureBand(args.distro, args.user, name=args.name, address=args.address,
                             prepared=host.prepared, scan_seconds=45) as band:
                band.bluez_studio = True
                try:
                    capture_studio(band, args.studio_dir, None, stop_requested=lambda: not present())
                except (EOFError, RuntimeError) as error:
                    if present():
                        detail = str(error) or (band.stderr[-1] if band.stderr else "BlueZ-Brücke beendet")
                        print(f"BlueZ versucht es erneut: {detail}", flush=True)
            if present():
                time.sleep(.4)


def capture(args, output):
    if getattr(args, "studio_presence", None):
        return capture_bluez_studio(args)
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="nelloz-fastpath-")))
        copy_profiles(args.legacy_dir, scratch)
        prepared = None
        if args.v1_handoff:
            warm_host = stack.enter_context(Band(args.distro, args.user, args.usb, args.firmware))
            prepared = warm_host.prepare_wsl()
            wait_on_windows(args.name)
        studio_capture = getattr(args, "studio_dir", None)
        scan_seconds = (25 if args.editing or studio_capture else 12) if args.v1_handoff else 55
        band = stack.enter_context(CaptureBand(args.distro, args.user, args.usb, args.firmware, args.name,
                                               args.address, prepared=prepared, report=lambda line: print(line, flush=True),
                                               scan_seconds=scan_seconds,
                                               trace=None if getattr(args, "studio_dir", None) else Trace(output)))
        band.reset_adapter = args.reset_adapter or (args.v1_handoff and not studio_capture)
        band.windows_handoff = args.v1_handoff
        band.studio_handoff = bool(studio_capture and args.v1_handoff)
        if studio_capture:
            from nelloz.studio_capture import capture as capture_studio
            capture_studio(band, args.studio_dir, args.seconds, direct=args.direct)
            return
        stop_before_connection = time.monotonic() + (scan_seconds + 30 if args.v1_handoff else 95)
        fist_calibration_path = scratch / "faustprofil.json"
        if args.editing:
            local = Path(__file__).parent / ".fastpath" / "faustprofil.json"
            local.parent.mkdir(exist_ok=True)
            if not local.exists() and fist_calibration_path.is_file():
                shutil.copyfile(fist_calibration_path, local)
            fist_calibration_path = local
        fist_path = getattr(args, "fist_profile", None) or default_fist_profile(fist_calibration_path)
        if fist_path.suffix.lower() != ".npz":
            fist_calibration_path = fist_path

        def expired():
            if band.live_since is None:
                return time.monotonic() >= stop_before_connection
            return time.monotonic() >= band.live_since + args.seconds

        mode = argparse.Namespace(
            mouse_only=False, profile=None, direct=args.direct, cursor_size=48, gain=None, word_pause=.52,
            invert_y=False, start_paused=False, stop_requested=expired,
            lfm_dir=args.legacy_dir / "legacy" / "v1" / ".lfm", speak_keys=False,
            edit_menu=args.editing, speech_model=STT_DIR if args.editing else None,
            fist_profile=fist_path, fist_calibration_path=fist_calibration_path,
            pointer_profile=scratch / "zeigerprofil.json",
            scroll_profile=scratch / "scrollprofil.json", game_bindings=scratch / "spielbelegung.json",
        )
        run(band, mode)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seconds", type=int, default=45, metavar="5–600")
    parser.add_argument("--distro", default="NeuralBandLab")
    parser.add_argument("--user", default="bandlab")
    parser.add_argument("--usb")
    parser.add_argument("--firmware", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--address")
    parser.add_argument("--direct", action="store_true", help="Use the existing direct L2CAP connection path")
    parser.add_argument("--reset-adapter", action="store_true", help="Power-cycle only the leased USB adapter")
    parser.add_argument("--v1-handoff", action="store_true",
                        help="Use V1 Windows discovery timing and authorize only the existing BlueZ bond")
    parser.add_argument("--editing", action="store_true", help="Enable the new edit menu and local dictation in the capture")
    parser.add_argument("--fist-profile", type=Path, help="Use an explicit JSON or NPZ fist model for this test")
    parser.add_argument("--studio-dir", type=Path, help="Record EMG and handwriting for the local Studio without Windows input")
    parser.add_argument("--studio-presence", type=Path, help="Keep the BlueZ studio session active while its browser is open")
    parser.add_argument("--restore", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.restore:
        return restore(args.restore)
    if not args.legacy_dir or not (args.out or args.studio_dir):
        parser.error("--legacy-dir and either --out or --studio-dir are required")
    if not 5 <= args.seconds <= (600 if args.studio_dir else 120):
        parser.error("--seconds is outside the capture duration range")
    if args.reset_adapter and not args.usb:
        parser.error("--reset-adapter requires --usb")
    if args.fist_profile:
        args.fist_profile = args.fist_profile.resolve()
        if args.studio_dir or not args.fist_profile.is_file():
            parser.error("--fist-profile requires an existing model file and a Windows input test")
    if args.studio_presence and (not args.studio_dir or not args.usb or args.v1_handoff or args.direct):
        parser.error("--studio-presence requires --studio-dir and --usb with the BlueZ GATT route")
    args.legacy_dir = args.legacy_dir.resolve()
    if args.v1_handoff:
        if not args.usb or args.direct or not re.fullmatch(r"Meta\s+Band[\s-]+[A-Z0-9]{4,}", args.name or "", re.I):
            parser.error("--v1-handoff requires --usb and the full --name and uses the GATT route")
        if find_spec("bleak") is None:
            sys.path.append(str(args.legacy_dir / "legacy" / "v1" / ".deps"))
        if find_spec("bleak") is None:
            parser.error("--v1-handoff requires bleak for Windows discovery")
    if not (args.legacy_dir / "nelloz-autostart.py").is_file():
        parser.error("--legacy-dir must identify the installed background launcher")
    marker = args.legacy_dir / "nelloz-auto.stop"
    if args.studio_presence:
        request_shared_stream(args)
        return 0
    watcher = None
    try:
        # Fail before touching the running V1 session if the WSL notification
        # reader cannot start on this host.
        host = Band(args.distro, args.user)
        command(host.wsl("/usr/bin/python3", "-c", "import dbus; from gi.repository import GLib"), timeout=10)
        helper = host.linux_path(Path(__file__).parent / "bridge/src/connectable-launch.py")
        command(host.wsl("/usr/bin/python3", helper, "--check", root=True), timeout=10)
        original_state = task_state()
        if original_state not in ("Ready", "Running"):
            raise RuntimeError(f"Unerwarteter Zustand des Hintergrunddiensts: {original_state}")
        with StopLease(marker):
            if original_state == "Running":
                watcher = subprocess.Popen(
                    [sys.executable, "-B", str(Path(__file__).resolve()), "--restore", str(marker)],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=HIDDEN | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
                deadline = time.monotonic() + 18
                while task_state() == "Running":
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Hintergrunddienst hat den Adapter noch nicht freigegeben.")
                    time.sleep(.3)
            print("FastPath verbindet das Band mit der vorhandenen Kopplung.", flush=True)
            capture(args, args.out)
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, EOFError, subprocess.SubprocessError) as error:
        print(f"FastPath: {error}", file=sys.stderr, flush=True)
        return 1
    finally:
        if watcher is not None:
            watcher.stdin.close()


if __name__ == "__main__":
    raise SystemExit(main())
