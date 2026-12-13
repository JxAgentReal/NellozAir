"""Run the archive reader, full training and compatibility checks without supervision."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep


ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / ".fastpath"
JOB = PROFILE_DIR / "emg2pose-full"
CANDIDATE = PROFILE_DIR / "hand-pose-full.npz"
PREVIOUS = PROFILE_DIR / "hand-pose-generalized.npz"
INSTALLED = PROFILE_DIR / "hand-pose.npz"
LEGACY = PROFILE_DIR / "hand-pose-v1.npz"
OUTPUT = ROOT.parent.parent / "outputs" / "NellozAir-Handgesten-Volltraining.json"


def command(*args, **kwargs):
    return subprocess.run([sys.executable, "-B", "-X", "utf8", "-u", *map(str, args)],
                          cwd=ROOT, **kwargs)


def wait_existing(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    kernel.WaitForSingleObject.restype = ctypes.c_ulong
    kernel.CloseHandle.argtypes = (ctypes.c_void_p,)
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if handle:
        try:
            print(f"Warte auf laufenden emg2pose-Download (PID {pid}).", flush=True)
            kernel.WaitForSingleObject(handle, 0xFFFFFFFF)
        finally:
            kernel.CloseHandle(handle)


def archive():
    remaining = 8
    state = JOB / "resume.json"
    while not (JOB / "complete.json").is_file():
        before = state.read_bytes() if state.is_file() else b""
        with (JOB / "reader.log").open("a", encoding="utf-8") as out, \
                (JOB / "reader-errors.log").open("a", encoding="utf-8") as err:
            result = command("training/emg2pose_archive.py", JOB, "--workers", 12, stdout=out, stderr=err)
        if result.returncode == 0:
            if not (JOB / "complete.json").is_file():
                raise RuntimeError("Archive reader succeeded without confirming archive coverage")
            return
        progressed = state.is_file() and state.read_bytes() != before
        remaining = 8 if progressed else remaining - 1
        if remaining <= 0:
            raise RuntimeError("Archive reader repeatedly failed without progress. See reader-errors.log.")
        print(f"Downloadprozess endete mit Code {result.returncode}. Fortsetzung in 30 Sekunden.", flush=True)
        sleep(30)


def publish():
    from nelloz.fist_transfer import TransferProfile
    from nelloz.hand_pose import HandPoseDecoder
    from train_hand_full import install

    report_file = CANDIDATE.with_suffix(".json")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    reference = TransferProfile(PROFILE_DIR / "faust-und-oeffnen.npz").reference
    decoder = HandPoseDecoder(CANDIDATE, reference)
    if decoder.version != 2 or decoder.has_active_detector():
        raise ValueError("The training candidate must be a version 2 practice profile")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(report_file, OUTPUT)
    if not report["wins_on_fixed_and_right"]:
        print("Das bisherige Modell bleibt installiert. Der Bericht enthält den vollständigen Vergleich.", flush=True)
        return
    command("-m", "unittest", "discover", "-s", "tests", "-q", check=True)
    command("benchmarks/quality_replay.py", "--reference", "../NellozAir", check=True)
    if INSTALLED.read_bytes() != CANDIDATE.read_bytes():
        install(INSTALLED, CANDIDATE, PREVIOUS)
    print("Neues Profil im FastPath-Übungsmodus eingebunden.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader", type=int, help="PID eines bereits gestarteten Archivlesers")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    JOB.mkdir(parents=True, exist_ok=True)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["PYTHONPATH"] = os.pathsep.join(map(str, (
        ROOT, PROFILE_DIR / "emg-train-deps", PROFILE_DIR / "emg-torch")))
    sys.path[:0] = os.environ["PYTHONPATH"].split(os.pathsep)
    keep_awake = ctypes.WinDLL("kernel32").SetThreadExecutionState
    keep_awake.argtypes = (ctypes.c_ulong,)
    keep_awake.restype = ctypes.c_ulong
    keep_awake(0x80000001)
    try:
        if args.reader:
            wait_existing(args.reader)
        archive()
        command("training/train_hand_full.py", JOB, PREVIOUS, LEGACY, PROFILE_DIR / "emg2pose-spectral",
                PROFILE_DIR / "emg2pose-features", CANDIDATE, "--epochs", args.epochs, check=True)
        publish()
        (JOB / "finished").write_text("Volltraining und Auswertung abgeschlossen.\n", encoding="utf-8")
    finally:
        keep_awake(0x80000000)


if __name__ == "__main__":
    main()
