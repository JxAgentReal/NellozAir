"""Replay Meta's pose regressor on people absent from the official training split."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from safetensors.torch import load_file

from emg2pose_data import RATE, read_bdf, targets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nelloz.hand_pose import POSES
from train_hand_pose import pose_labels


CHECKSUM = "95370f617756916c17b3c0d3d3f2f6fefd40f0f7c5236051cec4048ae92e64fd"
REVISION = "2a664d1ac40cb6b494018caa890ead1845b95c49"
WINDOW = 11_790
FINGER_BIN = 128


def load_reference(directory):
    sys.path.insert(0, str((directory / "reference").resolve()))
    from emg2pose.networks import Conv1dBlock, SequentialLSTM, TdsNetwork, TdsStage
    from emg2pose.pose_modules import VEMG2PoseWithInitialState

    weights = directory / "model.safetensors"
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKSUM:
        raise ValueError("The Meta weights do not match the pinned release")
    saved = load_file(weights)
    encoder = TdsNetwork(
        [Conv1dBlock(16, 256, 11, 5), Conv1dBlock(256, 256, 5, 2)],
        [TdsStage(256, 17, 4, 2, 16, 16, 9), TdsStage(256, 9, 2, 2, 16, 16, 5, 64)],
    )
    decoder = SequentialLSTM(84, 40, 512, num_layers=2, scale=.01)
    model = VEMG2PoseWithInitialState(encoder, decoder, num_position_steps=500).eval()
    mapped = {}
    for key in model.state_dict():
        if key.startswith("network.layers."):
            source = key.replace("network.layers.", "encoder.", 1)
        else:
            source = key.replace("decoder.mlp_out.1.", "final_layer.", 1)
        mapped[key] = saved[source]
    if len(mapped) != len(saved):
        raise ValueError("The reference architecture does not cover every learned tensor")
    model.load_state_dict(mapped, strict=True)
    return model


def roster(directory):
    with (directory / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    with (directory / "participants.tsv").open(newline="", encoding="utf-8") as file:
        names = {row["original_user"]: row["participant_id"] for row in csv.DictReader(file, delimiter="\t")}
    trained = {row["user"] for row in rows if row["split"] == "train"}
    held_out = {row["user"] for row in rows if row["split"] == "test"
                and row["generalization"] in ("user", "user_stage")}
    if trained & held_out or len(held_out) != 20:
        raise ValueError("Unexpected overlap in the official subject split")
    return {names[user] for user in held_out}


def expand_electrodes(kept):
    result = np.empty((*kept.shape[:-1], kept.shape[-1] * 2), dtype=kept.dtype)
    result[..., ::2] = kept
    result[..., 1::2] = (kept + np.roll(kept, -1, axis=-1)) * .5
    return result


def interpolated_electrodes(signal):
    return expand_electrodes(signal[..., ::2])


@torch.inference_mode()
def decode(model, emg):
    inputs = torch.from_numpy(np.ascontiguousarray(emg.transpose(0, 2, 1)))
    initial = inputs.new_zeros(inputs.shape[0], 20)
    inferred = model._predict_pose(inputs, initial)
    return model.align_predictions(inferred, inputs.shape[-1] - model.left_context).transpose(1, 2).numpy()


@torch.inference_mode()
def decode_causal(model, emg, *, stepper=None):
    """Keep the original weights and hold the latest available feature and pose."""
    inputs = torch.from_numpy(np.ascontiguousarray(emg.transpose(0, 2, 1)))
    output_length = inputs.shape[-1] - model.left_context
    feature_stride = 80
    pose_stride = RATE // model.rollout_freq
    if output_length < 1:
        raise ValueError("The encoder does not yet have enough history")
    features = model.network(inputs)
    if features.shape[-1] != (output_length + feature_stride - 1) // feature_stride:
        raise ValueError("Unexpected stride in the pinned Meta encoder")
    model.decoder.reset_state()
    decode_step = model.decoder if stepper is None else stepper
    if stepper is not None:
        stepper.reset()
    initial_steps = round(model.num_position_steps * model.rollout_freq / RATE)
    pose = inputs.new_zeros(inputs.shape[0], 20)
    trajectory = []
    for step, at in enumerate(range(0, output_length, pose_stride)):
        latest_feature = features[:, :, at // feature_stride]
        position, velocity = decode_step(torch.cat((latest_feature, pose), dim=1)).chunk(2, dim=1)
        pose = position if step < initial_steps else pose + velocity
        trajectory.append(pose)
    return torch.stack(trajectory, dim=1).repeat_interleave(pose_stride, dim=1)[:, :output_length].numpy()


class PackedLstm:
    """Apply input and recurrent LSTM weights together when decoding one step."""

    @torch.inference_mode()
    def __init__(self, decoder):
        source = decoder.lstm
        self.width = source.hidden_size
        self.output = decoder.mlp_out
        self.scale = decoder.scale
        self.layers = []
        for layer in range(source.num_layers):
            weight = torch.cat((getattr(source, f"weight_ih_l{layer}"),
                                getattr(source, f"weight_hh_l{layer}")), dim=1)
            bias = getattr(source, f"bias_ih_l{layer}") + getattr(source, f"bias_hh_l{layer}")
            self.layers.append((weight, bias))
        self.reset()

    def reset(self):
        self.state = [None] * len(self.layers)

    def __call__(self, sample):
        for index, (weights, bias) in enumerate(self.layers):
            state = self.state[index]
            if state is None:
                hidden = cell = sample.new_zeros(sample.shape[0], self.width)
            else:
                hidden, cell = state
            gates = torch.nn.functional.linear(torch.cat((sample, hidden), dim=1), weights, bias)
            take, forget, content, emit = gates.chunk(4, dim=1)
            cell = forget.sigmoid() * cell + take.sigmoid() * content.tanh()
            sample = emit.sigmoid() * cell.tanh()
            self.state[index] = (sample, cell)
        return self.output(sample) * self.scale


def score(inferred, truth, stage):
    valid = (np.max(np.abs(truth), axis=-1) > 2e-5) & np.isfinite(truth).all(axis=-1)
    error = np.abs(inferred - truth)[valid]
    count = truth.shape[1] // FINGER_BIN
    take = count * FINGER_BIN
    columns = (len(truth), count, FINGER_BIN, 20)
    observed = targets(np.median(truth[:, :take].reshape(columns), axis=2))
    estimated = targets(np.median(inferred[:, :take].reshape(columns), axis=2))
    eligible = valid[:, :take].reshape(len(truth), count, FINGER_BIN).mean(axis=-1) >= .97
    events = np.zeros((len(POSES), 3), dtype=np.int64)
    history = np.ones(7, dtype=int)
    for n, valid_bins in enumerate(eligible):
        # Pose-derived motion labels look back several bins. A valid current
        # estimate alone cannot establish motion across a capture gap.
        keep = np.convolve(valid_bins.astype(int), history, mode="full")[:count] == len(history)
        expected = pose_labels(observed[n], stage)[keep].astype(bool)
        subjects = pose_labels(estimated[n], stage)[keep].astype(bool)
        events += np.stack(((expected & subjects).sum(axis=0), (subjects & ~expected).sum(axis=0),
                            (expected & ~subjects).sum(axis=0)), axis=-1)
    return float(error.sum(dtype=np.float64)), error.size, events


def measure(model, file, samples_per_recording, *, include_causal=False):
    emg, joints = read_bdf(file)
    stages = file.stem.split("--")[0]
    starts = np.linspace(0, len(emg) - WINDOW, samples_per_recording, dtype=int)
    signals = np.stack([emg[at:at + WINDOW] for at in starts])
    truth = np.stack([joints[at + model.left_context:at + WINDOW] for at in starts])
    channel_approximation = interpolated_electrodes(signals)
    predicted = list(np.split(decode(model, np.concatenate((signals, channel_approximation))), 2))
    if include_causal:
        predicted.append(decode_causal(model, channel_approximation))
    return [score(part, truth, stages) for part in predicted]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--causal", action="store_true", help="Also test strict prefix-only 8-channel inference")
    args = parser.parse_args()
    if args.trials < 1 or args.windows < 1:
        parser.error("Choose at least one recording and one window")
    torch.set_num_threads(4)
    started = monotonic()
    official = roster(args.archive)
    model = load_reference(args.teacher)
    by_person = defaultdict(list)
    for path in sorted(args.recordings.glob("*.bdf")):
        _, person = path.stem.split("--")
        if person in official:
            by_person[person].append(path)
    if set(by_person) != official:
        raise ValueError("The local cache lacks recordings for part of the official held-out roster")
    trials = []
    for index, person in enumerate(sorted(by_person)):
        recordings = []
        for path in by_person[person]:
            with path.open("rb") as stream:
                stream.seek(236)
                if int(stream.read(8)) * RATE >= WINDOW:
                    recordings.append(path)
        if not recordings:
            raise ValueError(f"No supported benchmark window for {person}")
        # Spread stage coverage across people without selecting on model outputs.
        trials.extend((person, path) for path in np.roll(recordings, index)[:args.trials])
    layouts = ["all_16_electrodes", "8_electrodes_interpolated_to_16"]
    if args.causal:
        layouts.append("8_electrodes_strictly_causal")
    results = [{"absolute_error": 0., "count": 0, "events": np.zeros((len(POSES), 3), dtype=np.int64)}
               for _ in layouts]
    people = defaultdict(lambda: np.zeros((len(layouts), 2), dtype=np.float64))
    for index, (person, file) in enumerate(trials, 1):
        for layout, (error, count, labels) in enumerate(measure(model, file, args.windows, include_causal=args.causal)):
            row = results[layout]
            row["absolute_error"] += error
            row["count"] += count
            row["events"] += labels
            people[person][layout] += (error, count)
        if index % 5 == 0:
            print(f"{index}/{len(trials)} Aufnahmen ausgewertet", flush=True)

    report = {"checkpoint_revision": REVISION, "checkpoint_sha256": CHECKSUM,
              "participants": len(people), "recordings": len(trials), "windows_per_recording": args.windows,
              "initial_pose": "zero, no ground-truth initialization",
              "context_ms": model.left_context * 1000 / RATE,
              "label_provenance": "Kinematic proxies; event counts here are frame-based.",
              "layouts": {}, "subject_mae_degrees": {}}
    for name, row in zip(layouts, results):
        report["layouts"][name] = {
            "joint_mae_degrees": float(np.degrees(row["absolute_error"] / row["count"])),
            "joint_samples": row["count"],
            "frame_class_counts": {pose: dict(zip(("hit", "false", "missed"), map(int, event)))
                                   for pose, event in zip(POSES, row["events"])},
        }
    for person, rows in people.items():
        report["subject_mae_degrees"][person] = {name: float(np.degrees(err / n))
                                                  for name, (err, n) in zip(layouts, rows)}
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Blindtest: {len(people)} Personen, {len(trials)} Aufnahmen, {monotonic() - started:.0f} Sekunden.",
          flush=True)
    print({name: row["joint_mae_degrees"] for name, row in report["layouts"].items()}, flush=True)


if __name__ == "__main__":
    main()
