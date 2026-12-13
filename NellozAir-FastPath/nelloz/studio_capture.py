"""Export an explicit training session to the existing local studio."""
from contextlib import ExitStack
import json
from pathlib import Path
import time
from uuid import uuid4


def capture(band, directory, seconds, *, direct=False, stop_requested=lambda: False):
    root = Path(directory)
    root.mkdir(exist_ok=True, parents=True)
    session = f"nelloz-capture-{uuid4().hex}"
    now_ns = time.time_ns() - time.monotonic_ns()
    band.start(handwriting=True, emg=True, direct=direct)
    deadline = time.monotonic() + 85
    last_emg = None
    first_emg_deadline = None
    requested = False
    wrote_emg = wrote_scores = False
    with ExitStack() as streams:
        muscle = writing = motion = None
        while time.monotonic() < deadline and not stop_requested():
            now = time.monotonic()
            if last_emg is not None and now - last_emg > 3:
                raise RuntimeError("Das Band liefert keine EMG-Daten mehr.")
            if last_emg is None and first_emg_deadline is not None and now > first_emg_deadline:
                raise RuntimeError("Das Band ist verbunden, liefert aber noch keine EMG-Daten.")
            item = band.receive(.25)
            if not item:
                continue
            stamp, event = item
            kind = event["type"]
            if kind == "error":
                raise RuntimeError(event["message"])
            if kind in ("studio-searching", "studio-connecting"):
                if not requested:
                    deadline = time.monotonic() + 85
                print({"studio-searching": "BlueZ sucht. Jetzt Bandtaste kurz drücken.",
                       "studio-connecting": "BlueZ hat das Band erkannt. Verbindung läuft."}[kind], flush=True)
            if kind == "notice":
                print(f"Band meldet: {event['message']}", flush=True)
            if kind == "studio-emg-ready":
                print("EMG-Aufnahme vom Band bestätigt.", flush=True)
            if kind == "connected" and not requested:
                requested = True
                if seconds is None:
                    first_emg_deadline = time.monotonic() + 15
                else:
                    band.send("writing-on")
                deadline = time.monotonic() + seconds if seconds is not None else float("inf")
                print("Band authentifiziert. Studioaufnahme läuft; Windows-Eingabe ist aus.", flush=True)
            millis = (now_ns + round(stamp * 1_000_000_000)) // 1_000_000
            if kind in ("hand", "orientation", "gyro", "gesture"):
                if motion is None:
                    motion = streams.enter_context(
                        (root / f"{session}.events.jsonl").open("x", encoding="utf-8", buffering=1))
                motion.write(json.dumps({"host_received_unix_ms": millis, "event": event}, allow_nan=False) + "\n")
            if kind == "emg":
                values = event["values"]
                if len(values) != 128:
                    continue
                if muscle is None:
                    muscle = streams.enter_context(
                        (root / f"{session}.samples.jsonl").open("x", encoding="utf-8", buffering=1))
                last_emg = time.monotonic()
                muscle.write(json.dumps({"host_received_unix_ms": millis, "sequence": event["sequence"],
                                         "band_timestamp_us": event["at"],
                                         "samples": [values[i:i+8] for i in range(0, 128, 8)]}) + "\n")
                if not wrote_emg:
                    print("Studio: Live-EMG verfügbar.", flush=True)
                    wrote_emg = True
                    if seconds is None:
                        band.send("writing-on")
            elif kind == "scores":
                if writing is None:
                    writing = streams.enter_context(
                        (root / f"{session}.scores.jsonl").open("x", encoding="utf-8", buffering=1))
                writing.write(json.dumps({"ms": millis, "scores": event["scores"]}, allow_nan=False) + "\n")
                if not wrote_scores:
                    print("Studio: Handschriftsignale verfügbar.", flush=True)
                    wrote_scores = True
    if not wrote_emg and not wrote_scores and not stop_requested():
        raise RuntimeError("Die Studioaufnahme hat keine Bandsignale erhalten.")
