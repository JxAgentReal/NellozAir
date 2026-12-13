"""Causal alternative to the contact-and-release gate."""

from collections import deque

import numpy as np

from . import signal


CONSERVATIVE_THRESHOLD = 2.


class PeakGate:
    def __init__(self, quiet, threshold=1.5):
        self.threshold = threshold
        self.history = deque(signal.activity(quiet)[-112:], maxlen=160)
        self.center = np.quantile(self.history, .42, axis=0)
        self.scale = np.maximum(.11, 2.7 * np.median(np.abs(self.history - self.center), axis=0))
        self.clear()

    def clear(self):
        self.blocks = deque(maxlen=50)
        self.scores = deque(maxlen=16)
        self.onsets = deque()
        self.last = -100
        self.i = -1

    def push(self, block):
        self.i += 1
        self.blocks.append(block)
        level = signal.activity(block)[0]
        score = float(np.sort((level - self.center) / self.scale)[-3:].mean())
        self.scores.append(score)
        self.history.append(level)
        if self.i % 8 == 0:
            data = np.asarray(self.history)
            self.center = np.quantile(data, .42, axis=0)
            self.scale = np.maximum(.11, 2.7 * np.median(np.abs(data - self.center), axis=0))
        if len(self.scores) >= 8 and self.i - self.last >= 9:
            scores = list(self.scores)
            previous, peak, after = [float(np.dot(scores[j:j+3], [.2, .6, .2]))
                                     for j in (len(scores) - 5, len(scores) - 4, len(scores) - 3)]
            if peak >= self.threshold and peak >= previous and peak > after:
                activation = len(scores) - 3
                floor = max(0, activation - 6)
                while activation > floor and scores[activation - 1] > .7:
                    activation -= 1
                onset = self.i - (len(scores) - 1 - activation)
                self.onsets.append(onset)
                self.last = self.i
        if self.onsets and self.i >= self.onsets[0] + 15:
            onset = self.onsets.popleft()
            blocks = list(self.blocks)
            position = len(blocks) - 1 - (self.i - onset)
            if position >= 6:
                windows = [np.concatenate(blocks[position - phase:position - phase + 15])
                           for phase in (2, 4, 6)]
                return onset, windows
        return None
