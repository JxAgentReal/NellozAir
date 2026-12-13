"""Wait for the local archive, then run its full Meta gesture training."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import sleep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("teacher", type=Path)
    args = parser.parse_args()
    directory = args.archive.resolve()
    teacher = args.teacher.resolve()
    completion = directory / "complete.json"
    print("Meta-Volltraining wartet auf den vollständigen Archivlauf.", flush=True)
    while not completion.is_file():
        sleep(60)
    expected = json.loads(completion.read_text(encoding="utf-8"))["recordings"]
    while sum(1 for _ in (directory / "teacher-windows").glob("*.npz")) < expected:
        sleep(60)
    script = Path(__file__).with_name("train_meta_corpus.py")
    command = [sys.executable, "-B", "-X", "utf8", "-u"]
    fitted_teacher = teacher / "gesture-head-full.npz"
    if not fitted_teacher.is_file() or not fitted_teacher.with_suffix(".json").is_file():
        subprocess.run([*command, str(script), str(directory),
                        str(fitted_teacher), "--initial", str(teacher / "gesture-head.npz")], check=True)
    print("Meta-Volltraining und Blindtest abgeschlossen.", flush=True)
    print("Gepaarter Vergleich der schnellen EMG-Modelle beginnt.", flush=True)
    subprocess.run([*command, str(script.with_name("train_distilled_corpus.py")), str(directory),
                    str(fitted_teacher), str(teacher / "distilled-full.npz")], check=True)


if __name__ == "__main__":
    main()
