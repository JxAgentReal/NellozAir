"""Reproduce the live pose hold on contiguous frames and count gesture events."""

from collections import Counter
import math

import numpy as np

from nelloz.hand_features import BIN_SECONDS
from nelloz.hand_pose import HOLD, POSES, HandCommands


HOLD_FRAMES = tuple(math.ceil(HOLD[pose] / BIN_SECONDS) + 1 for pose in POSES)
COUNT_POSES = ("one", "two", "three")
COUNT_COLUMNS = tuple(POSES.index(pose) for pose in COUNT_POSES)
THREE_COLUMN = COUNT_COLUMNS[-1]
COUNT_STATES = tuple(frozenset(pose for i, pose in enumerate(COUNT_POSES) if mask & (1 << i))
                     for mask in range(8))


def intervals(mask, frames, hold_frames):
    observed = frames[mask]
    if not len(observed):
        return np.empty((0, 2), dtype=np.int64)
    breaks = np.flatnonzero(np.diff(observed) > 1)
    starts = np.r_[observed[0], observed[breaks + 1]] + hold_frames - 1
    ends = np.r_[observed[breaks], observed[-1]]
    valid = starts <= ends
    return np.column_stack((starts[valid], ends[valid]))


def count_events(predicted, truth, tolerance):
    match = 0
    cursor = 0
    delays = []
    for onset in predicted:
        while cursor < len(truth) and onset > truth[cursor, 1] + tolerance:
            cursor += 1
        if cursor < len(truth) and onset >= truth[cursor, 0] - tolerance:
            delays.append(int(onset - truth[cursor, 0]))
            match += 1
            cursor += 1
    return match, len(predicted) - match, len(truth) - match, delays


def gesture_quality(counts):
    hits, false, missed = np.asarray(counts)[:, :3].T
    measured = hits + false + missed > 0
    f05 = 1.25 * hits / np.maximum(1.25 * hits + false + .25 * missed, 1)
    return {"macro_f05": float(f05[measured].mean()) if measured.any() else 0.,
            "hit": int(hits.sum()), "false": int(false.sum()), "missed": int(missed.sum())}


def simulated_commands(frames, probabilities, thresholds):
    observed = []
    router = HandCommands(observed.append)
    last = -2
    for frame, active in zip(frames, probabilities >= thresholds):
        if frame != last + 1:
            router.clear()
        at = float(frame) * BIN_SECONDS
        router.tick(at)
        router.feed({pose for pose, present in zip(POSES, active) if present}, at)
        last = frame
    return Counter(observed)


def screenshot_frames(frames, count_active):
    """Replay the production counting state machine without dispatching OS actions."""
    if not count_active.any(axis=0).all():
        return []
    observed = []

    def dispatch(action):
        if action == "screenshot":
            observed.append(int(frame))

    router = HandCommands(dispatch)
    last = -2
    for frame, state in zip(frames, count_active @ np.array([1, 2, 4], dtype=np.uint8), strict=True):
        if frame != last + 1:
            router.clear()
        now = float(frame) * BIN_SECONDS
        router.tick(now)
        router.feed(COUNT_STATES[state], now)
        last = frame
    return observed


def counting_replay(recordings, thresholds, three_options):
    """Count screenshot commands and held three-finger poses for each threshold."""
    screenshot_counts = np.zeros((len(three_options), 3), dtype=np.int64)
    pose_counts = np.zeros_like(screenshot_counts)
    recordings_count = 0
    for frames, labels, scores in recordings:
        recordings_count += 1
        expected = screenshot_frames(frames, labels[:, COUNT_COLUMNS])
        expected = np.repeat(np.asarray(expected, dtype=np.int64)[:, None], 2, axis=1)
        true_three = intervals(labels[:, THREE_COLUMN], frames, HOLD_FRAMES[THREE_COLUMN])
        active = scores[:, COUNT_COLUMNS] >= np.asarray(thresholds)[list(COUNT_COLUMNS)]
        for i, threshold in enumerate(three_options):
            active[:, -1] = scores[:, THREE_COLUMN] >= threshold
            screenshots = screenshot_frames(frames, active)
            screenshot_counts[i] += count_events(screenshots, expected, tolerance=2)[:3]
            held_three = intervals(active[:, -1], frames, HOLD_FRAMES[THREE_COLUMN])
            pose_counts[i] += count_events(held_three[:, 0], true_three, tolerance=2)[:3]
    return screenshot_counts, pose_counts, recordings_count


def counting_summary(threshold, screenshots, poses):
    def counts(values):
        return dict(zip(("hit", "false", "missed"), map(int, values), strict=True))

    return {"threshold": float(threshold), "screenshots": counts(screenshots), "three_pose": counts(poses)}


def calibrate_three(recordings, thresholds):
    original = float(thresholds[THREE_COLUMN])
    options = np.unique(np.r_[original, np.maximum(original, np.minimum(original + np.arange(.01, .31, .01), .999))])
    screenshots, poses, size = counting_replay(recordings, thresholds, options)
    allowed = np.flatnonzero((screenshots[:, 0] >= screenshots[0, 0]) & (screenshots[:, 1] <= screenshots[0, 1])
                             & (poses[:, 0] >= poses[0, 0]))
    best = min(allowed, key=lambda i: (screenshots[i, 1], -screenshots[i, 0], poses[i, 1], -poses[i, 0], i))
    calibrated = list(thresholds)
    calibrated[THREE_COLUMN] = float(options[best])
    return calibrated, {"recordings": size, "before": counting_summary(original, screenshots[0], poses[0]),
                        "after": counting_summary(options[best], screenshots[best], poses[best])}


class GestureEventMetrics:
    def __init__(self, previous, candidate, *, activity_minimum=None):
        self.thresholds = (np.asarray(previous), np.asarray(candidate))
        self.activity_minimum = np.zeros(len(POSES)) if activity_minimum is None else activity_minimum
        self.counts = np.zeros((2, len(POSES), 3), dtype=np.int64)
        self.delays = [[[] for _ in POSES] for _ in self.thresholds]
        self.frames = 0
        self.recordings = 0
        self.offside_counts = np.zeros((2, len(POSES)), dtype=np.int64)
        self.offside_commands = (Counter(), Counter())
        self.offside_frames = 0
        self.offside_recordings = 0

    def update(self, frames, expected, before, after, *, offside=False, activity=None):
        if activity is not None:
            after = np.where(activity[:, None] >= self.activity_minimum, after, 0.)
        self.frames += len(frames)
        self.recordings += 1
        if offside:
            self.offside_frames += len(frames)
            self.offside_recordings += 1
            for model, probabilities in enumerate((before, after)):
                self.offside_commands[model].update(simulated_commands(frames, probabilities, self.thresholds[model]))
        for i, hold in enumerate(HOLD_FRAMES):
            target = intervals(expected[:, i], frames, hold)
            for model, probabilities in enumerate((before, after)):
                found = intervals(probabilities[:, i] >= self.thresholds[model][i], frames, hold)
                hit, false, missed, delays = count_events(found[:, 0], target, tolerance=2)
                self.counts[model, i] += (hit, false, missed)
                self.delays[model][i].extend(delays)
                if offside:
                    self.offside_counts[model, i] += len(found)

    def report(self):
        hours = self.frames * BIN_SECONDS / 3600
        report = {"recordings": self.recordings, "usable_hours": hours,
                  "matching_tolerance_ms": round(2 * BIN_SECONDS * 1000),
                  "label_source": "Kinematic proxies. No OS, IMU or hardware contact actions are replayed."}
        offside_hours = self.offside_frames * BIN_SECONDS / 3600
        report["non_instructed_wrist"] = {
            "recordings": self.offside_recordings, "usable_hours": offside_hours,
            "simulated_command_context": "No hardware contacts, pointing state, hand orientation or OS input.",
            "simulated_commands": {},
        }
        for model, name in enumerate(("prior", "candidate")):
            classes = {}
            for i, pose in enumerate(POSES):
                hits, wrong, missed = map(int, self.counts[model, i])
                delays = self.delays[model][i]
                classes[pose] = {"hit": hits, "false": wrong, "missed": missed,
                                 "precision": hits / (hits + wrong) if hits + wrong else None,
                                 "recall": hits / (hits + missed) if hits + missed else None,
                                 "false_per_hour": wrong / hours if hours else None,
                                 "median_offset_ms": float(np.median(delays) * BIN_SECONDS * 1000) if delays else None}
            report[name] = classes
            report["non_instructed_wrist"][name] = {
                pose: {"detections": int(count), "detections_per_hour": count / offside_hours if offside_hours else None}
                for pose, count in zip(POSES, self.offside_counts[model])
            }
            commands = self.offside_commands[model]
            report["non_instructed_wrist"]["simulated_commands"][name] = {
                "count_by_command": dict(commands),
                "total_per_hour": sum(commands.values()) / offside_hours if offside_hours else None,
            }
        return report


class EventThresholdCalibration:
    def __init__(self, proposed, *, fixed_poses=()):
        initial = np.asarray(proposed)
        nearby = initial[:, None] * [.70, .85, .95, 1.05, 1.10, 1.20, 1.30]
        self.thresholds = np.column_stack((initial, np.clip(nearby, .02, .999)))
        self.counts = np.zeros((*self.thresholds.shape, 4), dtype=np.int64)
        self.fixed_poses = frozenset(fixed_poses)

    def update(self, frames, expected, before, after, *, offside=False, activity=None):
        for i, hold in enumerate(HOLD_FRAMES):
            target = intervals(expected[:, i], frames, hold)
            options = self.thresholds[i, :1] if POSES[i] in self.fixed_poses else self.thresholds[i]
            for option, threshold in enumerate(options):
                found = intervals(after[:, i] >= threshold, frames, hold)
                hit, false, missed, _ = count_events(found[:, 0], target, tolerance=2)
                self.counts[i, option] += (hit, false, missed, len(found) if offside else 0)

    def select(self):
        limits = {}
        decisions = {}
        for i, pose in enumerate(POSES):
            row = self.counts[i]
            hits, false, missed, offside = row.T
            eligible = np.flatnonzero((hits >= max(5, hits[0])) & (false <= false[0]) & (offside <= offside[0]))
            # Keep the existing operating point unless the validation replay
            # supports the change without losing true events or adding errors.
            best = 0 if pose in self.fixed_poses else min(
                eligible, default=0, key=lambda j: (false[j] + missed[j], offside[j], j))
            limits[pose] = float(self.thresholds[i, best])
            decisions[pose] = {"window_threshold": float(self.thresholds[i, 0]), "event_threshold": limits[pose],
                               "original": self.summary(row[0]), "selected": self.summary(row[best])}
        return list(limits.values()), decisions

    @staticmethod
    def summary(row):
        return dict(zip(("hit", "false", "missed", "non_instructed_detections"), map(int, row)))


class ActivityCalibration:
    MINIMA = np.array([0., .05, .08, .12, .17, .22, .28, .35, .45, .55, .7, .85, 1.], dtype=np.float32)

    def __init__(self, thresholds):
        self.thresholds = np.asarray(thresholds)
        self.counts = np.zeros((len(POSES), len(self.MINIMA), 4), dtype=np.int64)
        self.offside = []

    def update(self, frames, expected, before, after, *, offside=False, activity=None):
        masks = after >= self.thresholds
        if offside:
            self.offside.append((frames, masks, activity))
        for i, hold in enumerate(HOLD_FRAMES):
            target = intervals(expected[:, i], frames, hold)
            for option, minimum in enumerate(self.MINIMA):
                found = intervals(masks[:, i] & (activity >= minimum), frames, hold)
                hit, false, missed, _ = count_events(found[:, 0], target, tolerance=2)
                self.counts[i, option] += (hit, false, missed, len(found) if offside else 0)

    def commands(self, minima):
        counts = Counter()
        for frames, detected, activity in self.offside:
            active = detected & (activity[:, None] >= minima)
            counts.update(simulated_commands(frames, active, .5))
        return counts

    def select(self):
        minima = np.zeros(len(POSES), dtype=np.float32)
        original_commands = self.commands(minima)
        current = original_commands
        for i, pose in enumerate(POSES):
            if pose == "spread" or not current:
                continue
            hit, false, missed, offside = self.counts[i].T
            eligible = np.flatnonzero((hit >= max(5, hit[0])) & (false <= false[0]) & (offside < offside[0]))
            ordered = sorted(eligible, key=lambda j: (offside[j], false[j] + missed[j], j))
            for option in ordered:
                minima[i] = self.MINIMA[option]
                trial = self.commands(minima)
                if sum(trial.values()) < sum(current.values()) and all(n <= current[k] for k, n in trial.items()):
                    current = trial
                    break
                minima[i] = 0.
        return minima, {
            "minimum_by_pose": {pose: float(level) for pose, level in zip(POSES, minima) if level},
            "non_instructed_recordings": len(self.offside),
            "original_commands": dict(original_commands),
            "selected_commands": dict(current),
        }
