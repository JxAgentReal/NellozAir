"""Fetch labelled windows from native NEMAR FRL Wrist Control BDF recordings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from math import ceil, floor
from pathlib import Path
import re
from urllib.request import Request, urlopen


INDEX = "https://zarr.nemar.org/nm000107/zarr/index.json"
RELEASE = "https://data.nemar.org/nm000107/v2.0.0/"
SECTIONS = (
    "hold_neutral_wrist_angle", "clockwise_wrist_circles", "counterclockwise_wrist_circles",
    "flexions_and_extensions", "ulnar_and_radial_deviations", "smooth_pursuit_task_high_gain_1",
)


def fetch(url, byte_range=None):
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    with urlopen(Request(url, headers=headers), timeout=24) as response:
        if byte_range:
            first, final = byte_range
            length = final - first + 1
            if response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {first}-{final}/"):
                raise ValueError(f"{url}: server did not return the requested BDF range")
        else:
            length = 2_000_000
        data = response.read(length + 1)
        if (byte_range and len(data) != length) or len(data) > length:
            raise ValueError(f"{url}: unexpected response length")
        return data


def bdf_info(raw):
    if raw[:8] != b"\xffBIOSEMI":
        raise ValueError("Invalid BDF magic")
    channel_count = int(raw[252:256])
    duration = float(raw[244:252])
    header_bytes = int(raw[184:192])
    entries = int(raw[236:244])

    def fields(offset, width, convert=str):
        start = 256 + offset * channel_count
        return [convert(raw[start + i * width:start + (i + 1) * width].decode("ascii").strip())
                for i in range(channel_count)]

    names = fields(0, 16)
    samples = fields(216, 8, int)
    channel_map = [names.index(f"EMG{i}") for i in range(16)]
    if (header_bytes != 256 * (channel_count + 1) or entries <= 0 or duration != 1
            or any(samples[i] != 2000 for i in channel_map)):
        raise ValueError("Unexpected NEMAR BDF record layout")
    return {"record_bytes": 3 * sum(samples), "header_bytes": header_bytes, "records": entries,
            "samples_per_record": samples, "channel_map": channel_map, "rate": 2000}


def extract(path, root):
    key = path.split("/")[0]
    target = root / key
    metadata = target / "ranges.json"
    if metadata.is_file():
        return key
    target.mkdir(exist_ok=True)
    url = RELEASE + path
    tab = fetch(url.removesuffix("_emg.bdf") + "_events.tsv").decode("utf-8-sig")
    rows = {r["stage_name"]: r for r in csv.DictReader(io.StringIO(tab), delimiter="\t")
            if r.get("stage_name") in SECTIONS and float(r["duration"]) > 4}
    if SECTIONS[0] not in rows or not set(SECTIONS[1:]) & rows.keys():
        raise ValueError(f"{key}: no labelled neutral and motion stages")
    bdf = fetch(url, (0, 4351))
    info = bdf_info(bdf)
    segments = {}
    for label in SECTIONS:
        if label not in rows:
            continue
        event = rows[label]
        onset = float(event["onset"])
        end = onset + min(float(event["duration"]), 24 if label == SECTIONS[-1] else 20)
        first_record, final_record = floor(onset), min(info["records"], ceil(end))
        first_byte = info["header_bytes"] + first_record * info["record_bytes"]
        end_byte = info["header_bytes"] + final_record * info["record_bytes"]
        samples = fetch(url, (first_byte, end_byte - 1))
        (target / f"{label}.bin").write_bytes(samples)
        segments[label] = {"onset": onset, "end": min(end, final_record), "first_record": first_record,
                           "last_record_exclusive": final_record}
    (target / "events.tsv").write_text(tab, encoding="utf-8")
    (target / "header.bdf").write_bytes(bdf)
    pending = metadata.with_suffix(".pending")
    pending.write_text(json.dumps({"path": path, "bdf": info, "segments": segments}, indent=2), encoding="utf-8")
    pending.replace(metadata)
    return key


def download(root, people, skip=0):
    root.mkdir(parents=True, exist_ok=True)
    index = json.loads(fetch(INDEX))
    (root / "index.json").write_text(json.dumps(index), encoding="utf-8")
    paths = {}
    for row in index["stores"]:
        path = row["path"]
        match = re.fullmatch(r"(sub-[0-9]+)/(ses-[0-9]+)/emg/\1_\2_task-wrist_emg\.bdf", path)
        if match and not row.get("derived"):
            paths.setdefault(match[1], path)
    picked = [paths[name] for name in sorted(paths)[skip:skip + people]]
    good, missing = [], {}
    with ThreadPoolExecutor(max_workers=8) as thread:
        pending = {thread.submit(extract, path, root): path for path in picked}
        for task, path in pending.items():
            try:
                good.append(task.result())
                print(good[-1], "complete", flush=True)
            except (OSError, ValueError, KeyError) as error:
                missing[path] = str(error)
                print(path, error, flush=True)
    (root / "fetch-summary.json").write_text(json.dumps({"source_commit": index["source_commit"],
                                                        "release": RELEASE, "completed": good, "excluded": missing}, indent=2),
                                                encoding="utf-8")
    if len(good) < 6:
        raise ValueError("Für den Benchmark fehlen vollständige NEMAR-Aufnahmen.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--people", type=int, default=16)
    parser.add_argument("--skip", type=int, default=0, help="skip this many participants in identifier order")
    args = parser.parse_args()
    if args.skip < 0 or args.people < 6:
        parser.error("--skip must be nonnegative and --people must be at least six")
    download(args.root, args.people, args.skip)
