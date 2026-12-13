"""Audit pose-label provenance per cached recording without inventing command intent."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from emg2pose_data import RATE, read_bdf, targets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.hand_pose import POSES
from gesture_replay_metrics import COUNT_COLUMNS, screenshot_frames


def metadata_for(archive):
    with (archive / "metadata.csv").open(newline="", encoding="utf-8-sig") as stream:
        return {row["filename"]: row for row in csv.DictReader(stream)}


def inspect_recording(path, teacher_path, info):
    with np.load(path, allow_pickle=False) as pack:
        emg, joints, invalid = (pack[key] for key in ("emg", "joints", "invalid"))
    if (emg.ndim != 3 or emg.shape[1:] != (5, 16) or joints.shape != (len(emg), 6)
            or invalid.shape != (len(emg),) or invalid.dtype.kind != "b"):
        raise ValueError("Unexpected spectral feature shapes or mask")
    valid = ~invalid & np.isfinite(emg).all(axis=(1, 2)) & np.isfinite(joints).all(axis=1)
    if np.any((joints[valid] < 0) | (joints[valid] > 1)):
        raise ValueError("Joint targets outside normalized range")
    row = {
        "stage": info["stage"], "recorded_wrist": info["side"], "instructed_wrist": info["moving_hand"],
        "split": info["split"], "pose_label_source": "recorded_joint_angles",
        "command_label": None, "command_status": "intent_not_annotated",
        "feature_bins": len(valid), "valid_feature_bins": int(valid.sum()),
    }
    if not teacher_path.is_file():
        return {**row, "status": "awaiting_pose_windows"}
    with np.load(teacher_path, allow_pickle=False) as pack:
        truth, frame, angles, heuristic = (pack[key] for key in ("truth", "frame", "angles", "heuristic"))
    if (truth.shape != (len(frame), len(POSES)) or heuristic.shape != truth.shape
            or truth.dtype.kind != "b" or heuristic.dtype.kind != "b"
            or frame.ndim != 1 or frame.dtype.kind not in "iu" or angles.shape != (len(frame), 7, 20)
            or (len(frame) and (frame[0] < 0 or np.any(np.diff(frame) < 128) or frame[-1] // 128 >= len(emg)))
            or not np.isfinite(angles).all()):
        raise ValueError("Invalid pose labels, prediction features or alignment")
    counts = dict(zip(POSES, map(int, truth.sum(axis=0)), strict=True))
    for label, allowed in (
        ("little-tap", info["stage"].startswith("FingerPinches")),
        ("ring-tap", info["stage"].startswith("FingerPinches")),
        ("middle-snap", info["stage"].startswith("IndividualFinger")),
        ("wiggle", info["stage"].startswith("Counting") or "Wiggling" in info["stage"]),
    ):
        if not allowed and counts[label]:
            raise ValueError(f"{label} label contradicts its pose-label stage filter")
    row.update(status="pose_only" if len(frame) and valid.any() else "no_usable_pose_windows",
               pose_windows=len(frame), positive_pose_windows=counts,
               non_instructed_wrist=info["moving_hand"] in ("left", "right") and info["moving_hand"] != info["side"],
               kinematic_123_replays=len(screenshot_frames(frame // 128, truth[:, COUNT_COLUMNS])))
    return row


def probe_raw(directory):
    if not directory or not directory.is_dir():
        return []
    by_stage = {}
    for path in sorted(directory.glob("*.bdf")):
        by_stage.setdefault(path.stem.split("--")[0], path)
    result = []
    for stage, path in by_stage.items():
        try:
            emg, angles = read_bdf(path)
            finite = np.isfinite(emg).all(axis=1) & np.isfinite(angles).all(axis=1)
            tracked = finite & (np.max(np.abs(angles), axis=1) >= 2e-5)
            result.append({"recording": path.name, "stage": stage, "raw_samples": len(emg), "sample_rate": RATE,
                           "emg_channels": emg.shape[1], "valid_tracking_fraction": float(tracked.mean()) if len(emg) else 0.,
                           "joint_target_ranges": (targets(angles[tracked]).min(axis=0).tolist(),
                                                   targets(angles[tracked]).max(axis=0).tolist()) if tracked.any() else None,
                           "command_label": None})
        except (OSError, ValueError, IndexError) as error:
            result.append({"recording": path.name, "stage": stage, "error": str(error)})
    return result


def audit_studio(directory, raw_directory):
    raw_files = []
    for path in sorted(raw_directory.glob("*.samples.jsonl")) if raw_directory else ():
        frames = bad = gaps = 0
        previous = None
        with path.open("rb") as stream:
            for line in stream:
                try:
                    raw = json.loads(line)
                    sequence, clock, samples = (raw[key] for key in ("sequence", "band_timestamp_us", "samples"))
                    if (type(sequence) is not int or type(clock) is not int or len(samples) != 16
                            or any(len(row) != 8 or any(type(v) is not int or not 0 <= v <= 65535 for v in row)
                                   for row in samples)):
                        raise ValueError("Invalid packet")
                except (ValueError, KeyError, TypeError):
                    bad += 1
                    continue
                if previous is not None and (sequence != previous[0] + 1 or abs(clock - previous[1] - 7812.5) >= 2500):
                    gaps += 1
                previous = sequence, clock
                frames += 1
        raw_files.append({"recording": path.name, "valid_packets": frames, "invalid_packets": bad,
                          "packet_discontinuities": gaps, "status": "recorded" if frames else "no_signal",
                          "label_source": "raw_signal_only"})
    labels = []
    if directory:
        for folder in ("beat", "fist", "hand"):
            for path in sorted((directory / folder).glob("*.json")):
                try:
                    record = json.loads(path.read_text(encoding="utf-8-sig"))
                except (OSError, ValueError) as error:
                    labels.append({"recording": path.name, "folder": folder, "error": str(error)})
                    continue
                if folder != "hand" and "trials" not in record:
                    continue
                trials = record.get("trials", [record])
                confirmed = record.get("version") == 2 and record.get("label_source") == "studio_prompt_user_confirmed"
                labels.append({"recording": path.name, "folder": folder, "role": record.get("role"),
                               "status": "discarded" if path.name.endswith(".discarded.json") else
                               "confirmed_attempt" if confirmed else "prompt_only",
                               "labels": dict(Counter(row.get("label", record.get("gesture", "unknown")) for row in trials)),
                               "command_label": record.get("intent") if confirmed else None})
    return {"raw_files": raw_files, "label_files": labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--raw-bdf", type=Path)
    parser.add_argument("--studio-data", type=Path)
    parser.add_argument("--studio-raw", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = metadata_for(args.archive)
    spectral = sorted((args.archive / "features").glob("*.npz"))
    teachers = args.archive / "teacher-windows"
    counts, by_stage = Counter(), Counter()
    snapshot = {"recordings": len(spectral), "archive_complete": (args.archive / "complete.json").is_file()}
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output, suffix=".part",
                                     delete=False) as stream:
        temporary = Path(stream.name)
        for i, path in enumerate(spectral, 1):
            try:
                stage, subject, name = path.stem.split("--", maxsplit=2)
                info = metadata[name]
                if stage != info["stage"]:
                    raise ValueError("Recording stage differs from official metadata")
                row = inspect_recording(path, teachers / path.name, info)
                row["participant"] = subject
                by_stage[stage] += 1
            except (OSError, KeyError, ValueError, IndexError) as error:
                row = {"status": "needs_review", "command_label": None, "error": str(error)}
            counts[row["status"]] += 1
            stream.write(json.dumps({"recording": path.name, **row}, allow_nan=False) + "\n")
            if i % 1000 == 0:
                print(f"{i}/{len(spectral)} Aufnahmen geprüft.", flush=True)
    temporary.replace(args.output / "recordings.jsonl")
    summary = {**snapshot, "by_status": dict(counts), "by_stage": dict(by_stage),
               "command_labels_confirmed": 0, "raw_bdf_probes": probe_raw(args.raw_bdf)}
    if args.studio_data or args.studio_raw:
        studio = audit_studio(args.studio_data, args.studio_raw)
        (args.output / "studio.json").write_text(json.dumps(studio, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "raw_bdf_probes"}), flush=True)


if __name__ == "__main__":
    main()
