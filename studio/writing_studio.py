"""Fit a small local adapter to the band decoder's 100-score output."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
from time import time
from uuid import uuid4

from studio_model import require


ALPHABET = "abcdefghijklmnopqrstuvwxyz"
FRAME_WIDTH = 100


def recent_scores(folder, start=None, end=None):
    source = max(Path(folder).glob("nelloz-capture-*.scores.jsonl"),
                 key=lambda path: path.stat().st_mtime_ns, default=None)
    if source is None:
        return []
    with source.open("rb") as stream:
        tail = 256_000 if start is None else 16_000_000
        if stream.seek(0, 2) > tail:
            stream.seek(-tail, 2)
            stream.readline()
        else:
            stream.seek(0)
        rows = []
        for line in stream:
            try:
                item = json.loads(line)
                stamp, values = item["ms"], item["scores"]
                if (type(stamp) is int and isinstance(values, list)
                        and 0 < len(values) <= 5000 and len(values) % FRAME_WIDTH == 0
                        and (start is None or start <= stamp <= end)
                        and all(type(v) in (int, float) and math.isfinite(v) and abs(v) < 1e6 for v in values)):
                    rows.append((stamp, values))
            except (ValueError, KeyError, TypeError):
                continue
        return rows


def evidence(rows):
    peaks = []
    for _, values in rows:
        for offset in range(0, len(values), FRAME_WIDTH):
            frame = values[offset:offset + FRAME_WIDTH]
            merged = [max(frame[i], frame[i + 26]) for i in range(26)]
            foreground = max(merged)
            if foreground >= max(frame[52:99]) and foreground >= frame[99] - 1.609438:
                peaks.append([max(-8., value - foreground) for value in merged])
    require(len(peaks) >= 2, "Kein deutliches Schreibsignal. Buchstabe erneut schreiben.")
    return [max(row[i] for row in peaks) for i in range(26)]


def predicted(features, bias):
    return max(range(26), key=lambda i: features[i] + bias[i])


def fit(train, check):
    counts = Counter(row["label"] for row in train)
    bias = [0.] * 26
    examples = {i: [] for i in range(26)}
    for row in train:
        i = ALPHABET.index(row["label"])
        rival = max(v for j, v in enumerate(row["features"]) if i != j)
        examples[i].append(rival - row["features"][i])
    for i, differences in examples.items():
        if len(differences) >= 3:
            bias[i] = min(1.0, max(0., median(differences) + .12))
    # Penalize false promotions globally and require a gain on a separate take.
    before = after = 0
    old_hits, new_hits = Counter(), Counter()
    for row in check:
        want = ALPHABET.index(row["label"])
        old = predicted(row["features"], [0.] * 26) == want
        new = predicted(row["features"], bias) == want
        before += old
        after += new
        old_hits[row["label"]] += old
        new_hits[row["label"]] += new
    measured = {row["label"] for row in check}
    covered = {ALPHABET[i] for i, value in enumerate(bias) if value > 0}
    passed = (len(check) >= 12 and len(measured) >= 4 and covered <= measured and after > before
              and all(new_hits[label] >= old_hits[label] for label in measured))
    return {"version": 1, "bias": bias, "before": before, "after": after, "total": len(check),
            "passed": passed, "counts": dict(counts)}


def save_session(capture, target, payload):
    role, trials = payload.get("role"), payload.get("trials")
    require(role in ("train", "check") and isinstance(trials, list) and 1 <= len(trials) <= 52,
            "Ungültige Handschriftsitzung.")
    now = round(time() * 1000)
    if trials and isinstance(trials[0], dict) and type(trials[0].get("start")) is int:
        captured = recent_scores(capture, max(now - 240_000, trials[0]["start"]), now + 250)
    else:
        captured = []
    accepted = []
    previous_end = 0
    for row in trials:
        require(isinstance(row, dict), "Ungültiger Schreibversuch.")
        label, start, end = row.get("label"), row.get("start"), row.get("end")
        require(isinstance(label, str) and len(label) == 1 and label in ALPHABET
                and type(start) is int and type(end) is int
                and now - 240_000 <= start < end <= now + 250 and 500 <= end - start <= 4000
                and start >= previous_end, "Ungültiges Zeitfenster.")
        previous_end = end
        try:
            features = evidence((stamp, values) for stamp, values in captured if start <= stamp <= end)
        except ValueError:
            continue
        accepted.append({"label": label, "features": features})
    require(accepted, "Keine gültigen Handschriftsignale. Starte zuerst die FastPath-Studioaufnahme.")
    folder = Path(target) / "handwriting"
    folder.mkdir(exist_ok=True, parents=True)
    ident = uuid4().hex
    with (folder / f"{ident}.session.json").open("x", encoding="utf-8") as file:
        json.dump({"role": role, "examples": accepted}, file)
    sessions = sorted(folder.glob("*.session.json"), key=lambda file: file.stat().st_mtime_ns)
    training = [json.loads(file.read_text(encoding="utf-8")) for file in sessions[:-1][-20:]]
    if role == "train":
        return {"message": f"{len(accepted)}/{len(trials)} Schreibversuche gespeichert. Nächsten Block als Prüfung aufnehmen."}
    trained = fit([row for session in training if session["role"] == "train" for row in session["examples"]],
                  accepted)
    if trained["passed"]:
        with (folder / f"{ident}.handwriting.json").open("x", encoding="utf-8") as file:
            json.dump(trained, file)
    outcome = f"{trained['before']} → {trained['after']} von {trained['total']} Buchstaben"
    if trained["passed"]:
        return {"message": outcome + ". Geprüftes Profil gespeichert.", "profile": f"{ident}.handwriting.json"}
    return {"message": outcome + ". Kein neues Profil freigegeben."}
