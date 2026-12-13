"""Stream the original emg2pose archive into resumable, compact feature files."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import sys
import tarfile
from threading import local
from time import monotonic, sleep
from urllib.request import Request, urlopen

import h5py
import numpy as np

from emg2pose_data import RATE, targets
from fist_download import fetch, write_cached

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.hand_features import BIN_SECONDS, trace


ARCHIVE = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_dataset.tar"
METADATA = "https://fb-ctrl-oss.s3.amazonaws.com/emg2pose/emg2pose_metadata.csv"
PARTICIPANTS = "https://data.nemar.org/nm000281/v1.0.5/participants.tsv"
RANGE_SIZE = 24 * 1024 * 1024


class ArchiveRanges:
    """Provide an ordered stream with bounded prefetch across independent HTTP ranges."""

    def __init__(self, total, offset, workers, *, stop=None):
        self.total = total
        self.stop = total if stop is None else stop
        self.offset = offset
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.pending = deque()
        self.buffer = b""
        self.position = 0

    def __enter__(self):
        for _ in range(self.workers):
            self.prefetch()
        return self

    def __exit__(self, *_):
        self.pool.shutdown(cancel_futures=True)

    def prefetch(self):
        if self.offset < self.stop:
            end = min(self.stop, self.offset + RANGE_SIZE) - 1
            self.pending.append(self.pool.submit(self.fetch_range, self.offset, end))
            self.offset = end + 1

    def fetch_range(self, start, end):
        blob, received = fetch(ARCHIVE, f"{start}-{end}")
        if received != f"bytes {start}-{end}/{self.total}" or len(blob) != end - start + 1:
            raise OSError(f"Unexpected data for archive range {start}-{end}: {received}")
        return blob

    def read(self, size):
        if self.position == len(self.buffer):
            if not self.pending:
                return b""
            self.buffer = self.pending.popleft().result()
            self.position = 0
            self.prefetch()
        end = self.position + size
        data = self.buffer[self.position:end]
        self.position += len(data)
        return data


def table_file(directory, name, url):
    path = directory / name
    if not path.is_file():
        write_cached(path, fetch(url)[0])
    return path


def save_progress(path, payload):
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(10):
        try:
            write_cached(path, data)
            return
        except PermissionError:
            if attempt == 9:
                raise
            # A status reader can hold the destination without FILE_SHARE_DELETE on Windows.
            sleep(.1 * (attempt + 1))


def reference_tables(directory):
    with table_file(directory, "participants.tsv", PARTICIPANTS).open(encoding="utf-8", newline="") as stream:
        participants = {row["original_user"]: row["participant_id"] for row in csv.DictReader(stream, delimiter="\t")}
    with table_file(directory, "metadata.csv", METADATA).open(encoding="utf-8-sig", newline="") as stream:
        recordings = {row["filename"]: row for row in csv.DictReader(stream)}
    if len(recordings) != 25_253 or len(participants) != 193:
        raise ValueError(f"Unexpected emg2pose release: {len(recordings)} recordings, {len(participants)} participants")
    if {row["user"] for row in recordings.values()} != set(participants):
        raise ValueError("Participant IDs must match NEMAR for the existing held-out split")
    return recordings, participants


def feature_filename(info, participants):
    return f"{info['stage']}--{participants[info['user']]}--{info['filename']}.npz"


def verify_feature_names(archive, paths):
    recordings, participants = reference_tables(archive)
    expected = {feature_filename(row, participants) for row in recordings.values()}
    actual = {path.name for path in paths}
    if expected != actual:
        missing, extra = expected - actual, actual - expected
        raise ValueError(f"Archive coverage differs from the original metadata: "
                         f"{len(missing)} missing, {len(extra)} unexpected; "
                         f"examples missing={sorted(missing)[:3]}, unexpected={sorted(extra)[:3]}")


class TeacherFeatures:
    def __init__(self, checkpoint, directory):
        sys.path.insert(0, str(checkpoint / "deps"))
        import torch
        from benchmark_meta_pose import PackedLstm
        from train_meta_gesture_head import features_from_samples, load_reference, save_features

        torch.set_num_threads(1)
        self.checkpoint = checkpoint
        self.directory = directory
        self.directory.mkdir(exist_ok=True)
        self.local = local()
        self.load_reference = load_reference
        self.recurrent = PackedLstm
        self.features_from_samples = features_from_samples
        self.save_features = save_features

    def write(self, name, emg, angles, stage):
        if not hasattr(self.local, "model"):
            self.local.model = self.load_reference(self.checkpoint)
            self.local.stepper = self.recurrent(self.local.model.decoder)
        rows = self.features_from_samples(self.local.model, emg, angles, stage,
                                          causal=True, stepper=self.local.stepper)
        self.save_features(self.directory / name, rows)


def convert(blob, feature_name, spectral, teacher, info):
    with h5py.File(io.BytesIO(blob), "r") as source:
        group = source["emg2pose"]
        if (group.attrs["sample_rate"] != RATE
                or any(group.attrs[key] != info[key] for key in ("filename", "user", "stage", "side"))):
            raise ValueError(f"Unexpected raw recording metadata: {feature_name}")
        ts = group["timeseries"]
        emg = ts["emg"]
        angles = ts["joint_angles"]
    if teacher is not None:
        teacher.write(feature_name, emg, angles, info["stage"])
    if spectral is None:
        return
    levels = trace(emg, RATE)
    span = round(RATE * BIN_SECONDS)
    angles = angles[:len(levels) * span].reshape(-1, span, 20)
    invalid = ((np.max(np.abs(angles), axis=-1) < 2e-5) | ~np.isfinite(angles).all(axis=-1)).mean(axis=-1) > .03
    invalid |= ~np.isfinite(levels).all(axis=(1, 2))
    angles = np.nan_to_num(angles, nan=0., posinf=0., neginf=0.)
    with spectral.with_suffix(".part").open("wb") as stream:
        np.savez(stream, emg=levels.astype(np.float16),
                 joints=targets(np.median(angles, axis=1)).astype(np.float16), invalid=invalid)
    spectral.with_suffix(".part").replace(spectral)


def ingest(source, directory, recordings, participants, *, offset, total, limit, marker,
           teacher=None, teacher_only=False, stop_at=None):
    features = directory / "features"
    features.mkdir(exist_ok=True)
    pending = deque()
    initial_count = sum(1 for _ in features.glob("*.npz"))
    count = initial_count
    teacher_count = sum(1 for _ in teacher.directory.glob("*.npz")) if teacher is not None else 0
    start = monotonic()
    committed = offset
    last_saved = count + teacher_count

    def progress():
        return {"offset": committed, "total_bytes": total, "cached": count, "teacher_cached": teacher_count}

    def commit_one():
        nonlocal count, teacher_count, committed, last_saved
        future, end, new_spectral, new_teacher = pending.popleft()
        if future is not None:
            future.result()
            count += new_spectral
            teacher_count += new_teacher
        committed = end
        if count + teacher_count - last_saved >= 10:
            save_progress(marker, progress())
            last_saved = count + teacher_count
        if ((new_spectral and (count % 50 == 0 or count == initial_count + 1))
                or (teacher_only and new_teacher and teacher_count % 50 == 0)):
            elapsed = max(monotonic() - start, .001)
            print(f"{count}/{len(recordings)} Aufnahmen | {teacher_count} Meta-Auswertungen"
                  f" | {end / 1e9:.2f}/{total / 1e9:.2f} GB verarbeitet"
                  f" | {(end - offset) / 1e6 / elapsed:.1f} MB/s", flush=True)

    with ThreadPoolExecutor(max_workers=4 if teacher is None else 2) as processors:
        with tarfile.open(fileobj=source, mode="r|", bufsize=512 * 1024) as archive:
            selected = 0
            for entry in archive:
                if not entry.isfile() or not entry.name.endswith(".hdf5"):
                    continue
                name = Path(entry.name).stem
                info = recordings[name]
                feature_name = feature_filename(info, participants)
                target = features / feature_name
                new_spectral = not teacher_only and not target.is_file()
                new_teacher = teacher is not None and not (teacher.directory / feature_name).is_file()
                future = None
                if new_spectral or new_teacher:
                    with archive.extractfile(entry) as stream:
                        future = processors.submit(convert, stream.read(), feature_name, target if new_spectral else None,
                                                   teacher if new_teacher else None, info)
                end = offset + archive.offset
                pending.append((future, end, new_spectral, new_teacher))
                if len(pending) >= 5:
                    commit_one()
                selected += 1
                if (limit and selected >= limit) or (stop_at is not None and end >= stop_at):
                    break
            while pending:
                commit_one()
    save_progress(marker, progress())

    full_spectral_run = not limit and not teacher_only
    if full_spectral_run and count != len(recordings):
        raise ValueError(f"Archive ended with {count}/{len(recordings)} recordings")
    if full_spectral_run:
        verify_feature_names(directory, features.glob("*.npz"))
        write_cached(directory / "complete.json", json.dumps({
            "recordings": count, "participants": len(participants), "archive_bytes": total,
            "left": sum(row["side"] == "left" for row in recordings.values()),
            "right": sum(row["side"] == "right" for row in recordings.values()),
            "stages": sorted({row["stage"] for row in recordings.values()}),
        }, indent=2).encode("utf-8"))
    print(f"Merkmalsextraktion abgeschlossen: {count} Aufnahmen, {teacher_count} Meta-Auswertungen", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--archive", type=Path, help="Local archive for an offline smoke test")
    parser.add_argument("--limit", type=int, help="Stop after this many members for a smoke test")
    parser.add_argument("--teacher", type=Path, help="Write causal Meta features alongside the spectral files")
    parser.add_argument("--teacher-until", type=int, help="Recover the existing archive prefix for the Meta path")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    recordings, participants = reference_tables(args.directory)
    mode = args.directory / "teacher-mode.json"
    teacher_dir = args.teacher
    if teacher_dir is None and mode.is_file():
        teacher_dir = Path(json.loads(mode.read_text(encoding="utf-8"))["checkpoint_directory"])
    teacher_only = args.teacher_until is not None
    if teacher_only and teacher_dir is None:
        parser.error("--teacher-until requires a configured Meta checkpoint")
    marker = args.directory / ("teacher-backfill-resume.json" if teacher_only else "resume.json")
    offset = json.loads(marker.read_text(encoding="utf-8"))["offset"] if marker.exists() else 0
    if teacher_only and offset >= args.teacher_until:
        return
    if args.archive:
        total = args.archive.stat().st_size
        source = args.archive.open("rb")
        source.seek(offset)
    else:
        with urlopen(Request(ARCHIVE, method="HEAD"), timeout=30) as response:
            total = int(response.headers["Content-Length"])
        source = ArchiveRanges(total, offset, args.workers, stop=args.teacher_until)
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8"))["total_bytes"] != total:
        raise ValueError("The archive size differs from the saved resume point")
    print(f"Start bei {offset / 1e9:.2f} GB von {total / 1e9:.2f} GB", flush=True)
    teacher = TeacherFeatures(teacher_dir.resolve(), args.directory / "teacher-windows") if teacher_dir else None
    with source:
        ingest(source, args.directory, recordings, participants, offset=offset,
               total=total, limit=args.limit, marker=marker, teacher=teacher,
               teacher_only=teacher_only, stop_at=args.teacher_until)


if __name__ == "__main__":
    main()
