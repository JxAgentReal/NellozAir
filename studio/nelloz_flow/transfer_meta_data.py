"""Fetch only official training participants from Meta's seekable TAR exports."""

import argparse
import csv
import re
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen


BASE = "https://fb-ctrl-oss.s3.amazonaws.com/neuromotor-data/data"


def range_request(url, start, end):
    reply = urlopen(Request(url, headers={"Range": f"bytes={start}-{end}"}), timeout=55)
    if reply.status != 206:
        reply.close()
        raise OSError("Meta-Archiv lieferte keinen Teilbereich.")
    return reply


def meta_train_names(root, task):
    with (root / "reference" / f"{task}_corpus.csv").open(newline="", encoding="utf-8-sig") as file:
        records = defaultdict(list)
        for row in csv.DictReader(file):
            records[Path(row["dataset"]).name].append(row)
        return {name: rows[0]["user_number"] for name, rows in records.items()
                if all(row["split"] == "train" for row in rows)}


def fetch(root, task, participants, archive_name="small_subset.tar"):
    wanted = meta_train_names(root, task)
    known = {wanted[p.name] for p in root.glob(f"{task}_*.hdf5") if p.name in wanted}
    print(f"{task}: {len(known)} complete training participants present.", flush=True)
    url = f"{BASE}/{task}/{archive_name}"
    offset = 0
    while len(known) < participants:
        with range_request(url, offset, offset + 511) as reply:
            header = reply.read()
        if not header.strip(b"\0"):
            break
        member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
        filename = Path(member.name).name
        payload = offset + 512
        if member.isfile() and re.fullmatch(r"[a-z0-9_]+\.hdf5", filename) and filename in wanted and wanted[filename] not in known:
            dest = root / filename
            pending = dest.with_suffix(".partial")
            print(f"{task}: pulling official train file {filename} ({member.size/1e6:.0f} MB).", flush=True)
            with range_request(url, payload, payload + member.size - 1) as reply, pending.open("wb") as stream:
                shutil.copyfileobj(reply, stream, 1024 * 1024)
            if pending.stat().st_size != member.size:
                raise OSError("Meta-Datendatei wurde nicht vollständig geladen.")
            pending.replace(dest)
            known.add(wanted[filename])
        offset = payload + (member.size + 511) // 512 * 512
    print(f"{task}: {len(known)} complete training participants available.", flush=True)
    return len(known)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.root, "handwriting", 2)
    if not fetch(args.root, "discrete_gestures", 1):
        fetch(args.root, "discrete_gestures", 1, "full_data.tar")
