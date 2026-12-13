"""Headless Nelloz launcher for this laptop's existing Meta Band enrollment."""

import argparse
import subprocess
import ctypes
import os
from pathlib import Path
import sys
import time


root = Path(__file__).resolve().parent
project = root / "NellozAir-FastPath"
legacy = root / "legacy" / "v1"
previous = root / "local"
sys.path.insert(0,str(root))
from device import configuration
stop_file = root / "nelloz-auto.stop"
log_path = root / "nelloz-auto.log"
sys.path[:0] = [str(project), str(project / ".deps"), str(legacy / ".deps")]

def announce(message):
    print(time.strftime("%H:%M:%S") + "  " + message, flush=True)


def serve_bluez(host_type, band_type, run, args, firmware, stopped):
    device = configuration()
    profile = (device["distro"],device["user"])
    failures = 0
    while not stopped():
        try:
            with host_type(*profile, device["usb"], firmware) as host:
                host.prepare_host()
                announce("BlueZ bereit. Adapter bleibt für erneute Verbindungen in WSL.")
                while not stopped():
                    with band_type(*profile, name=device["name"], prepared=host.prepared,
                                   scan_seconds=45, report=announce) as band:
                        band.bluez_studio = True
                        try:
                            run(band, args)
                        except (OSError, EOFError, RuntimeError) as exc:
                            if stopped():
                                return
                            failures = 0 if band.live_since is not None else failures + 1
                            announce(f"BlueZ verbindet erneut: {exc}")
                            if failures >= 3:
                                failures = 0
                                raise
                    if not stopped():
                        time.sleep(.4)
        except (OSError, RuntimeError, EOFError, subprocess.SubprocessError) as exc:
            announce(f"BlueZ-Adapter wird erneut vorbereitet: {exc}")
            for _ in range(15):
                if stopped():
                    return
                time.sleep(.2)


def main():
    if log_path.is_file() and log_path.stat().st_size > 512_000:
        log_path.replace(root / "nelloz-auto.previous.log")
    sys.stdout = sys.stderr = log_path.open("a", encoding="utf-8", buffering=1)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel.CreateMutexW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    mutex = kernel.CreateMutexW(None, False, r"Local\NellozNeuralBackground260")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:
        kernel.CloseHandle(mutex)
        return
    announce("FastPath-Autostart lädt.")
    from capture_windows import CaptureBand
    from nelloz.band import Band
    from nelloz.cli import run
    from nelloz.fist import default_fist_profile
    from nelloz.lfm import MODEL_DIR
    from nelloz.dictation import MODEL_DIR as STT_DIR

    os.environ["PYTHONUTF8"] = "1"
    previous.mkdir(exist_ok=True)
    fist_calibration = root / "faustprofil.json"
    # A maintenance restart can preserve an explicit Alt+S pause once.
    pause_once = root / "nelloz-pause-once.flag"
    start_paused = pause_once.is_file()
    if start_paused:
        pause_once.unlink(missing_ok=True)
        announce("Pause übernommen. Alt+S setzt fort.")
    if not (root/"personal-13/focus260/full-551.npz").is_file():
        raise SystemExit("Install the runtime pack first.")
    args = argparse.Namespace(mouse_only=False, profile=None, direct=False, cursor_size=48, hand_gestures="personal67",
                              speech_model=STT_DIR, lfm_dir=MODEL_DIR,
                              fist_profile=default_fist_profile(fist_calibration),
                              fist_calibration_path=fist_calibration, pointer_profile=root / "zeigerprofil.json",
                              scroll_profile=root / "scrollprofil.json",
                              game_bindings=root / "spielbelegung.json",
                              gain=None, word_pause=.52,
                              invert_y=False, start_paused=start_paused, stop_requested=stop_file.is_file,
                              scroll_trace=root / "nelloz-scroll.probe",
                              shared_studio=previous / "studio-bluez")
    firmware = previous / "intel-firmware"
    if not all((firmware / f"ibt-0093-0291.{ext}").is_file() for ext in ("ddc","sfi")):
        firmware = None
    announce("InstantConnect is watching for the configured band.")
    try:
        serve_bluez(Band, CaptureBand, run, args, firmware, stop_file.is_file)
    finally:
        kernel.CloseHandle(ctypes.c_void_p(mutex))
        announce("Hintergrundstart beendet.")


if __name__ == "__main__":
    main()
