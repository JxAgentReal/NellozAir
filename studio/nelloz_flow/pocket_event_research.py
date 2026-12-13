"""Adapt public Meta research recordings to the causal event input, for pretraining."""

import numpy as np

from . import signal
from .pocket_event_signal import CausalEnvelope, THREE
from .transfer_meta_data import meta_train_names


def clips(root):
    import h5py
    import pandas as pd

    names = meta_train_names(root, "discrete_gestures")
    for path in sorted(root.glob("discrete_gestures*.hdf5")):
        if path.name not in names:
            continue
        prompts = pd.read_hdf(path, "prompts")
        stages = pd.read_hdf(path, "stages")
        practice = [(row.start, row.end) for row in stages.itertuples() if "practice" in row.name]
        marks = {
            "index": [row.time for row in prompts.itertuples() if row.name == "index_press"
                      and not any(first <= row.time <= end for first, end in practice)],
            "middle": [row.time for row in prompts.itertuples() if row.name == "middle_press"
                       and not any(first <= row.time <= end for first, end in practice)],
            "rest": [start for row in stages.itertuples() if row.name == "null"
                     for start in np.arange(row.start + .85, row.end - .55, .90)],
        }
        with h5py.File(path) as file:
            readings = file["data"]
            clocks = readings.fields("time")[:]
            for name in THREE:
                # Limit each subject and class evenly over the whole recording.
                positions = np.unique(np.linspace(0, len(marks[name]) - 1, min(160, len(marks[name]))).astype(int))
                for position in positions:
                    time = marks[name][position]
                    first = int(clocks.searchsorted(time - .72))
                    last = first + 68 * signal.HOP
                    if last > len(clocks) or abs(float(clocks[last - 1] - clocks[first]) - (last - first - 1) / 2000) > .003:
                        continue
                    offset = float(time - clocks[first])
                    point = round(offset * 2000 / signal.HOP)
                    raw = readings.fields("emg")[first:last][:, ::2]
                    quiet = raw[:960]
                    yield names[path.name], name, CausalEnvelope(quiet).batch(raw), point, raw, quiet
