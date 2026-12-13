"""Download public gesture recordings into the local FastPath cache."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import random
import re
import struct
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib


EPN_URL = "https://zenodo.org/records/4421500/files/EMG-EPN612%20Dataset.zip?download=1"
GRAB_URL = "https://physionet-open.s3.amazonaws.com/grabmyo/1.1.0"
LOCAL_HEADER = struct.Struct("<4s5H3I2H")
REQUEST_INTERVAL = 0.62


def fetch(url, byte_range=None, wait=None):
    headers = {"User-Agent": "NellozAir-EMG-Research/1.0", "Accept-Encoding": "identity"}
    if byte_range:
        headers["Range"] = "bytes=" + byte_range
    for attempt in range(5):
        if wait:
            wait()
        try:
            with urlopen(Request(url, headers=headers), timeout=35) as response:
                region = response.headers.get("Content-Range", "")
                if byte_range and (response.status != 206 or not region):
                    raise ValueError(f"Expected a partial response from {url}")
                if byte_range and not byte_range.startswith("-") and not region.startswith(f"bytes {byte_range}/"):
                    raise ValueError(f"Unexpected download range {region}")
                return response.read(), region
        except (HTTPError, URLError, TimeoutError, ValueError) as error:
            if attempt == 4 or isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            pause = min(16, 2 ** attempt)
            if isinstance(error, HTTPError) and error.code == 429:
                pause = max(pause, int(error.headers.get("Retry-After", "60")))
            time.sleep(pause)


def write_cached(path, data):
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(path)


class ArchiveTail(io.RawIOBase):
    def __init__(self, total_size, tail):
        self.size = total_size
        self.start = total_size - len(tail)
        self.data = tail
        self.position = 0

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.size)[whence]
        self.position = origin + offset
        return self.position

    def read(self, n=-1):
        offset = self.position - self.start
        if not 0 <= offset <= len(self.data):
            raise OSError("The ZIP index is outside the downloaded tail")
        result = self.data[offset:] if n < 0 else self.data[offset:offset + n]
        self.position += len(result)
        return result


def fetch_epn(folder, train_limit, test_limit):
    folder.mkdir(parents=True, exist_ok=True)
    tail, region = fetch(EPN_URL + "&entry=central_directory", "-1048576")
    size = int(region.rsplit("/", 1)[1])
    with zipfile.ZipFile(ArchiveTail(size, tail)) as archive:
        members = archive.infolist()
    rng = random.Random(612)
    groups = []
    for split, limit in (("training", train_limit), ("testing", test_limit)):
        match = re.compile(rf"EMG-EPN612 Dataset/{split}JSON/(user\d+)/\1\.json")
        group = [(split, match.fullmatch(row.filename)[1], row) for row in members if match.fullmatch(row.filename)]
        rng.shuffle(group)
        groups.append(group[:limit])
    entries = [item for pair in zip(*groups) for item in pair]
    entries += groups[0][len(groups[1]):] + groups[1][len(groups[0]):]

    lock = Lock()
    earliest = 0.0

    def limit_requests():
        nonlocal earliest
        with lock:
            now = time.monotonic()
            delay = max(0, earliest - now)
            earliest = max(now, earliest) + REQUEST_INTERVAL
        if delay:
            time.sleep(delay)

    def member(entry):
        split, participant, row = entry
        path = folder / f"{split}-{participant}.deflate"
        if path.is_file() and path.stat().st_size == row.compress_size:
            return
        if row.compress_type != zipfile.ZIP_DEFLATED:
            raise ValueError(f"Unexpected compression method for {row.filename}")
        start = row.header_offset
        end = start + LOCAL_HEADER.size + row.compress_size + 1024
        block, _ = fetch(EPN_URL + f"&entry={split}-{participant}", f"{start}-{end}", limit_requests)
        header = LOCAL_HEADER.unpack_from(block)
        if header[0] != b"PK\x03\x04":
            raise ValueError(f"Invalid ZIP entry for {row.filename}")
        start = LOCAL_HEADER.size + sum(header[-2:])
        compressed = block[start:start + row.compress_size]
        decoded = zlib.decompress(compressed, -15)
        if len(decoded) != row.file_size or zlib.crc32(decoded) != row.CRC:
            raise ValueError(f"ZIP CRC mismatch for {row.filename}")
        write_cached(path, compressed)

    completed = 0
    with ThreadPoolExecutor(max_workers=8) as executor:
        for _ in executor.map(member, entries):
            completed += 1
            if completed % 20 == 0 or completed == len(entries):
                print(f"EPN-612: {completed}/{len(entries)} persons", flush=True)


def fetch_grab(folder, trial_count):
    folder.mkdir(parents=True, exist_ok=True)
    # Labels 15/16/17 in the original protocol are hand open/close/rest.
    # The remaining tasks supply distractors for grab, wrist and finger movement.
    entries = [(day, participant, gesture, trial)
               for day in (1, 3) for participant in range(1, 44)
               for gesture in (1, 4, 7, 11, 12, 15, 16, 17)
               for trial in ((1, 4)[:trial_count] if gesture >= 15 else (1,))]
    start_sample, stop_sample = 1536, 6656
    byte_range = f"{start_sample * 64}-{stop_sample * 64 - 1}"

    def recording(entry):
        day, participant, gesture, trial = entry
        parent = f"session{day}_participant{participant}"
        name = f"{parent}_gesture{gesture}_trial{trial}"
        stem = folder / name
        if stem.with_suffix(".seg").exists() and stem.with_suffix(".hea").exists():
            return
        url = f"{GRAB_URL}/Session{day}/{parent}/{name}"
        header, _ = fetch(url + ".hea")
        binary, _ = fetch(url + ".dat", byte_range)
        if len(binary) != (stop_sample - start_sample) * 64:
            raise ValueError(f"Unexpected GRABMyo recording length for {name}")
        write_cached(stem.with_suffix(".hea"), header)
        write_cached(stem.with_suffix(".seg"), binary)

    with ThreadPoolExecutor(max_workers=12) as executor:
        for complete, _ in enumerate(executor.map(recording, entries), 1):
            if complete % 100 == 0 or complete == len(entries):
                print(f"GRABMyo: {complete}/{len(entries)} recordings", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("epn", "grab"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=306)
    parser.add_argument("--test", type=int, default=128)
    parser.add_argument("--trials", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if args.dataset == "epn":
        fetch_epn(args.output, args.train, args.test)
    else:
        fetch_grab(args.output, args.trials)


if __name__ == "__main__":
    main()
