"""Separate sustained-hand recordings; fingertip models are never overwritten."""
import json
import math
from statistics import median
from pathlib import Path
from studio_model import BAND_HZ, require

LABELS = ("rest", "fist", "open")
NEGATIVES = ("relax", "move", "click", "scroll", "write", "reach")
MODES = ("beat", "transition", "negative", "test")


def features(samples):
    for start in range(0, len(samples)-128, 128):
        a, b = samples[start:start+128], samples[start+1:start+129]
        yield [math.log1p(math.sqrt(sum((y[c]-x[c])**2 for x, y in zip(a, b))/128))
               for c in range(8)]


def distance(row, center, scales):
    return math.sqrt(sum(((x-y)/s)**2 for x, y, s in zip(row, center, scales))/8)


def classify(row, profile):
    scales = profile["scales"]
    ranked = sorted((distance(row, center, scales), label)
                    for label, center in profile["centers"].items())
    best, pose = ranked[0]
    if best > 3 or ranked[1][0] - best < .5:
        return None
    if pose != "rest" and any(distance(row, center, scales) <= best + .25
                              for center in profile.get("reject_centers", [])):
        return None
    return pose


def score(profile, trials):
    counts = {}
    for trial in trials:
        predicted = [classify(row, profile) for row in features(trial["samples"])]
        label = trial["label"]
        if label in NEGATIVES:
            # Three consecutive windows are required by the live pose gate.
            triggered = any(a == b == c and a in ("fist", "open")
                            for a,b,c in zip(predicted,predicted[1:],predicted[2:]))
            hit = not triggered
        else:
            hit = any(a == b == c == label for a,b,c in zip(predicted,predicted[1:],predicted[2:]))
        totals = counts.setdefault(label, [0, 0])
        totals[0] += hit
        totals[1] += 1
    return counts


def latest_profile(folder):
    files = sorted(folder.glob("*.faustprofil.json"), key=lambda file: file.stat().st_mtime_ns)
    return json.loads(files[-1].read_text(encoding="utf-8")) if files else None


def save_round(folder, data, identity):
    trials = data.get("trials")
    mode = data.get("mode", "beat")
    require(mode in MODES, "Ungültige Faust-Trainingsart.")
    require(isinstance(trials, list) and 1 <= len(trials) <= 36, "Keine gültigen EMG-Fenster. Erst das Band verbinden.")
    for row in trials:
        require(isinstance(row, dict) and row.get("label") in (LABELS + NEGATIVES if mode == "test" else NEGATIVES if mode == "negative" else LABELS)
                and type(row.get("block")) is int and 0 <= row["block"] < 4
                and type(row.get("ms")) is int, "Ungültiger Faust-Versuch.")
        samples = row.get("samples")
        require(isinstance(samples, list) and len(samples) == BAND_HZ // 2 and
                all(isinstance(s, list) and len(s) == 8 and
                    all(type(v) is int and 0 <= v <= 65535 for v in s) for s in samples),
                "Ungültige EMG-Werte.")
    target = Path(folder) / "fist"
    target.mkdir(exist_ok=True)
    with (target / f"{identity}.json").open("x", encoding="utf-8") as handle:
        json.dump({"bpm": 40 if mode == "beat" else None, "mode": mode,
                   "validation_block": 3, "trials": trials}, handle)
    message = f"{len(trials)} gültige Fenster lokal gespeichert."
    prior = latest_profile(target)
    if mode == "test":
        require(prior is not None, "Testsitzung gespeichert. Für die Auswertung fehlt noch ein Faustprofil.")
        counts = score(prior, trials)
        return {"message": message + " Test: " + " · ".join(f"{label} {good}/{total}"
                                                             for label, (good, total) in counts.items())}
    check = [row for row in trials if row["block"] == 3]
    if mode == "negative":
        require(prior is not None, "Gegenbeispiele gespeichert. Trainiere zuerst ein Faustprofil.")
        train = [row for row in trials if row["block"] != 3]
        require(len(train) >= 12 and len(check) >= 6, "Zu wenige lückenlose Verwechslungsbewegungen.")
        centers = [[median(col) for col in zip(*features(row["samples"]))] for row in train]
        candidate = {**prior, "version": 2, "reject_centers": centers}
        # A negative-only pass cannot justify trading away genuine gesture recall.
        sources = sorted(target.glob("*.json"), key=lambda file: file.stat().st_mtime_ns, reverse=True)
        for file in sources:
            document = json.loads(file.read_text(encoding="utf-8"))
            positive = [row for row in document.get("trials", []) if row["label"] in ("fist", "open")
                        and (document.get("mode") == "test" or row["block"] == 3)]
            if {row["label"] for row in positive} == {"fist", "open"}:
                break
        else:
            return {"message": message + " Für den Vergleich fehlen getrennte positive Prüfversuche."}
        old, new = score(prior, check + positive), score(candidate, check + positive)
        preserves = all(new[label][0] >= old[label][0] and new[label][0] / new[label][1] >= .7
                        for label in ("fist", "open"))
        gain = sum(new[label][0] - old[label][0] for label in old if label in NEGATIVES)
        if not preserves or gain <= 0:
            return {"message": message + " Gegenbeispiele verbessern das Profil in der Prüfung nicht ausreichend."}
    else:
        fit = {label: [feature for row in trials if row["label"] == label and row["block"] != 3
                       for feature in features(row["samples"])] for label in LABELS}
        if any(len(rows) < 14 for rows in fit.values()):
            return {"message": message + " Für ein geprüftes Profil fehlen Trainingswiederholungen."}
        centers = {label: [median(row[c] for row in fit[label]) for c in range(8)] for label in LABELS}
        scales = [max(.18, 1.4826 * median(abs(row[c]-centers[label][c])
                  for label in LABELS for row in fit[label])) for c in range(8)]
        candidate = {"version": 1, "centers": centers, "scales": scales}
        counts = score(candidate, check)
        if any(label not in counts or counts[label][1] < 2 or counts[label][0] / counts[label][1] < .7
               for label in LABELS):
            return {"message": message + " Kontrollblock nicht bestanden. Kein neues Profil gespeichert."}
        if prior is not None:
            baseline = score(prior, check)
            if any(counts[label][0] < baseline[label][0] for label in LABELS):
                return {"message": message + " Das bestehende Profil war in mindestens einer Haltung besser."}
            if prior.get("reject_centers"):
                return {"message": message + " Das vorhandene Profil enthält geprüfte Gegenbeispiele und bleibt erhalten."}
    profile = target / f"{identity}.faustprofil.json"
    with profile.open("x", encoding="utf-8") as handle:
        json.dump(candidate, handle)
    return {"message": message + " Kontrollblock bestanden.", "profile": profile.name}
