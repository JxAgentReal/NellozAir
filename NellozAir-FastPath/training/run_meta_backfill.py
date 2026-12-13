"""Replay the already downloaded archive prefix into the new Meta feature cache."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    directory = args.archive.resolve()
    mode = json.loads((directory / "teacher-mode.json").read_text(encoding="utf-8"))
    end = int(mode["backfill_until"])
    marker = directory / "teacher-backfill-resume.json"
    script = Path(__file__).with_name("emg2pose_archive.py")

    def position():
        return json.loads(marker.read_text(encoding="utf-8"))["offset"] if marker.is_file() else 0

    failures = 0
    while position() < end:
        before = position()
        args = [sys.executable, "-B", "-X", "utf8", "-u", str(script), str(directory),
                "--workers", "4", "--teacher-until", str(end)]
        result = subprocess.run(args)
        if result.returncode == 0 and position() < end:
            raise RuntimeError("Meta backfill ended before the saved archive boundary")
        if result.returncode:
            failures = 0 if position() > before else failures + 1
            if failures >= 8:
                raise RuntimeError("Meta backfill repeatedly failed without moving the checkpoint")
            print(f"Meta-Vorlauf pausiert nach Fehler {result.returncode}. Fortsetzung in 30 Sekunden.", flush=True)
            sleep(30)
    print(f"Meta-Vorlauf abgeschlossen bei {end / 1e9:.2f} GB.", flush=True)


if __name__ == "__main__":
    main()
