"""Beat-aligned training for the sustained whole-hand gestures."""
from array import array
import json
import math
from pathlib import Path
import tempfile
import time
import wave

from .calibration import await_enter
from .fist import FistProfile, MuscleFeatures, POSES


PERIOD = 1.5
BLOCKS = 4
REPS = 3
MIN_WINDOWS = 8
CUES = {"rest": ("LOCKER", 550), "fist": ("FAUST SCHLIESSEN UND HALTEN", 880),
        "open": ("HAND ÖFFNEN UND HALTEN", 690)}


def cues():
    return [(block, repetition, pose) for block in range(BLOCKS)
            for repetition in range(REPS) for pose in POSES]


def fit_blocks(blocks):
    examples = {pose: [row for block in blocks[:-1] for attempt in block[pose] for row in attempt]
                for pose in POSES}
    if any(not rows for rows in examples.values()):
        raise ValueError("Für mindestens eine Haltung fehlen Trainingsfenster.")
    profile = FistProfile.fit(examples)
    test = blocks[-1]
    metrics = {}
    for pose in POSES:
        rows = [row for attempt in test[pose] for row in attempt]
        hits = sum(profile.classify(row) == pose for row in rows)
        metrics[pose] = (hits, len(rows))
    return profile, metrics


def write_cue(path, frequency):
    frames = array("h", (round(7400 * math.sin(2 * math.pi * frequency * i / 16000) *
                                  min(1., i / 80, (1599 - i) / 160)) for i in range(1600)))
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(frames.tobytes())


def train_to_beat(band, destination):
    import msvcrt
    import winsound

    await_enter(band, "Faust-Beattraining: 40 BPM, 4 Blöcke mit je 3 Runden. "
                "Jeweils auf dem Signal bewegen, dann bis zum nächsten Signal halten. Enter startet, Esc bricht ab.")

    def collect(until, source=None, start=None):
        samples = []
        prior = None
        discontinuity = False
        while time.monotonic() < until:
            if msvcrt.kbhit() and msvcrt.getwch() == "\x1b":
                raise RuntimeError("Faust-Beattraining abgebrochen.")
            wait = min(.045, max(0., until - time.monotonic()))
            item = band.receive(wait)
            if not item:
                continue
            stamp, event = item
            if event["type"] == "error":
                raise RuntimeError(event["message"])
            if (source is None or event["type"] != "emg" or stamp < start + .40
                    or stamp >= until - .12):
                continue
            sequence = event.get("sequence")
            if not isinstance(sequence, int) or prior is not None and sequence != prior + 1:
                discontinuity = True
            prior = sequence
            row = source.feed(event)
            if row is not None:
                samples.append(row)
        return [] if discontinuity else samples

    blocks = [{pose: [] for pose in POSES} for _ in range(BLOCKS)]
    with tempfile.TemporaryDirectory(prefix="nelloz-fist-cue-") as directory:
        paths = {pose: str(Path(directory) / f"{pose}.wav") for pose in POSES}
        for pose in POSES:
            write_cue(paths[pose], CUES[pose][1])
        flag = winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT
        anchor = time.monotonic()
        try:
            for count in range(4):
                print(f"Einzählen {count + 1}/4", flush=True)
                winsound.PlaySound(paths["rest"], flag)
                collect(anchor + (count + 1) * PERIOD)
            for step, (block, rep, pose) in enumerate(cues()):
                start = anchor + (step + 4) * PERIOD
                print(f"Block {block + 1}/{BLOCKS} · Runde {rep + 1}/{REPS} · {CUES[pose][0]}", flush=True)
                winsound.PlaySound(paths[pose], flag)
                samples = collect(start + PERIOD, MuscleFeatures(), start)
                if len(samples) >= MIN_WINDOWS:
                    blocks[block][pose].append(samples)
                else:
                    print("Wiederholung verworfen: zu wenige lückenlose EMG-Fenster.", flush=True)
        finally:
            winsound.PlaySound(None, 0)

    destination = Path(destination)
    archive = destination.with_name(destination.stem + "-beat-data.json")
    archive.parent.mkdir(parents=True, exist_ok=True)
    temp = archive.with_suffix(".tmp")
    temp.write_text(json.dumps({"version": 1, "bpm": 40, "held_out_block": BLOCKS, "blocks": blocks},
                               ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(archive)
    if any(len(block[pose]) < 2 for block in blocks for pose in POSES):
        raise RuntimeError("Zu wenige lückenlose Wiederholungen in einem Block. Das vorige Profil bleibt aktiv.")
    profile, scores = fit_blocks(blocks)
    print("Kontrollblock: " + " · ".join(f"{CUES[pose][0]} {hit}/{total}"
                                         for pose, (hit, total) in scores.items()), flush=True)
    if any(not total or hit / total < .7 for hit, total in scores.values()):
        raise RuntimeError("Der Kontrollblock trennt die Haltungen noch nicht sicher. Das vorige Profil bleibt aktiv.")
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps({"version": 1, "scales": profile.scales, "centers": profile.centers},
                               indent=2) + "\n", encoding="utf-8")
    temp.replace(destination)
    print(f"Faust-Beattraining gespeichert: {destination}", flush=True)
