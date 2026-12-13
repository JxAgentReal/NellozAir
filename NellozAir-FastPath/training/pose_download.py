"""Fetch selected right-hand emg2pose BDF sessions from the public NEMAR mirror."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random

from fist_download import fetch, write_cached


INDEX = "https://zarr.nemar.org/nm000281/zarr/index.json"
BASE = "https://data.nemar.org/nm000281/v1.0.5/"
STAGES = (
    "ShakaVulcanPeace", "IndividualFingerPointingSnap", "DoorknobFingerGraspFistGrab",
    "CountingUpDownFaceSideAway", "CountingUpDownFingerWigglingSpreading",
    "FingerWigglingSpreading", "FingerPinchesSingleFingerPinchesMultiple",
    "GraspPunchCloseFar", "HandClawGraspFlicks", "OneHandedFreeStyle",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--people", type=int, default=30)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    content = args.index.read_bytes() if args.index else fetch(INDEX)[0]
    wanted = {stage: {} for stage in STAGES}
    for row in json.loads(content)["stores"]:
        path = row["path"]
        if not path.endswith("_recording-right_emg.bdf"):
            continue
        subject = path.split("/", 1)[0]
        for stage in wanted.keys() & row["trial_types"].keys():
            wanted[stage].setdefault(subject, path)
    rng = random.Random(281)
    pools = []
    for stage, records in wanted.items():
        subjects = sorted(records)
        rng.shuffle(subjects)
        pools.append([(stage, subject, records[subject]) for subject in subjects[:args.people]])
    entries = [item for level in range(args.people) for pool in pools if level < len(pool)
               for item in (pool[level],)]

    def download(item):
        stage, subject, source = item
        path = args.directory / f"{stage}--{subject}.bdf"
        if path.is_file():
            return
        blob, _ = fetch(BASE + source)
        if len(blob) < 200_000 or blob[:8] != b"\xffBIOSEMI":
            raise ValueError(f"Unexpected BDF header for {source}")
        write_cached(path, blob)

    with ThreadPoolExecutor(max_workers=8) as executor:
        for count, _ in enumerate(executor.map(download, entries), 1):
            if count % 25 == 0 or count == len(entries):
                print(f"emg2pose: {count}/{len(entries)} BDF recordings", flush=True)


if __name__ == "__main__":
    main()
