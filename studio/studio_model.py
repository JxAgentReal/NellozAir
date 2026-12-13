"""Session-isolated, standard-library gesture baseline."""
from collections import Counter
from hashlib import sha256
import json
import math
import random
import re
import statistics

LEGACY_LABELS = ("rest", "index", "middle")
LABELS = (*LEGACY_LABELS, "ring", "little")
BAND_PROFILE = "meta-neural-band-raw-v1"
BAND_TAP_PROFILE = "meta-neural-band-tap-v1"
BAND_HZ = 2048
TAP_SAMPLES = 480
TAP_REPETITIONS = 80
MIN_TRIALS = 6
SYNTHETIC_PROFILE = "demo-generated-v1"
ID = re.compile(r"[A-Za-z0-9_.-]{1,80}")
DIGEST = re.compile(r"[a-f0-9]{64}")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def obj(value):
    require(isinstance(value, dict), "JSON-Objekt erwartet.")
    return value


def identifier(value):
    require(isinstance(value, str) and ID.fullmatch(value),
            "ID erwartet: 1–80 Zeichen aus A–Z, 0–9, Punkt, Unterstrich oder Strich.")
    return value


def integer(value, minimum, maximum, message):
    require(type(value) is int and minimum <= value <= maximum, message)
    return value


def number(value, limit=1e9):
    require(type(value) in (int, float) and -limit <= value <= limit,
            "Endlicher numerischer Messwert oder Modellparameter erwartet.")
    return float(value)


def profile(value):
    value = obj(value)
    channels = value.get("channels")
    require(isinstance(channels, list) and 1 <= len(channels) <= 32,
            "Profil: 1–32 Kanalnamen in ihrer tatsächlichen Reihenfolge angeben.")
    channels = [identifier(channel) for channel in channels]
    require(len(set(channels)) == len(channels), "Profil enthält doppelte Kanalnamen.")
    source = identifier(value.get("source"))
    synthetic = value.get("synthetic")
    require(type(synthetic) is bool and synthetic == (source == SYNTHETIC_PROFILE),
            "Profil muss synthetische Daten eindeutig kennzeichnen.")
    return {"source": source, "synthetic": synthetic, "channels": channels,
            "sample_hz": integer(value.get("sample_hz"), 20, BAND_HZ, "Profil: 20–2048 Hz erwartet.")}


def gesture_labels(values):
    keys = set(values)
    if keys == set(LABELS):
        return LABELS
    require(keys == set(LEGACY_LABELS), "Erwartet: Ruhe und die Fingerpaare mit dem Daumen.")
    return LEGACY_LABELS


def features(samples, config):
    tap = config["source"] == BAND_TAP_PROFILE
    count = TAP_SAMPLES if tap else round(config["sample_hz"] / 2)
    require(isinstance(samples, list) and len(samples) == count, f"Genau {count} Messzeilen erwartet.")
    rows = []
    for row in samples:
        require(isinstance(row, list) and len(row) == len(config["channels"]),
                "Anzahl der Messkanäle passt nicht zum Profil.")
        rows.append([number(value) + 0.0 for value in row])
    digest = sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()
    values = []
    offset = 32768 if config["source"] in (BAND_PROFILE, BAND_TAP_PROFILE) else 0
    for channel in zip(*rows):
        # A tap has distinct activation and release phases. Keep their channel energies separate.
        segments = (channel[:160], channel[160:320], channel[320:]) if tap else (channel,)
        for segment in segments:
            center = statistics.mean(segment) if tap else offset
            rms = math.sqrt(statistics.mean((value - center) ** 2 for value in segment))
            change = statistics.mean(abs(a - b) for a, b in zip(segment, segment[1:]))
            values.extend((math.log(max(1e-12, rms)), math.log(max(1e-12, change))))
    return values, digest


def session(value):
    value = obj(value)
    require(type(value.get("v")) is int and value["v"] == 1, "Sitzungsformat v1 erwartet.")
    key = identifier(value.get("session_id"))
    role = value.get("role")
    require(role in ("train", "validation", "test"), "Sitzungsrolle train, validation oder test erwartet.")
    config = profile(value.get("profile"))
    trials = value.get("trials")
    maximum = TAP_REPETITIONS * len(LABELS) if config["source"] == BAND_TAP_PROFILE else 90
    require(isinstance(trials, list) and 3 * MIN_TRIALS <= len(trials) <= maximum,
            f"Je Sitzung 6 Versuche pro Klasse und höchstens {maximum} Versuche insgesamt.")
    rows, intervals, hashes, ids = [], [], set(), set()
    for index, trial in enumerate(trials, 1):
        try:
            trial = obj(trial)
            trial_id = identifier(trial.get("trial_id"))
            require(trial_id not in ids, "Versuchs-ID doppelt.")
            ids.add(trial_id)
            label = trial.get("label")
            require(label in LABELS, "Unbekanntes Gestenlabel.")
            start = integer(trial.get("start_ms"), 1, 8_000_000_000_000,
                            "Absolute Startzeit in Unix-Millisekunden erwartet.")
            vector, digest = features(trial.get("samples"), config)
            require(digest not in hashes, "Identisches Messfenster mehrfach enthalten.")
            hashes.add(digest)
            end = start + math.ceil(len(trial["samples"]) * 1000 / config["sample_hz"])
            intervals.append((start, end))
            rows.append((label, vector))
        except ValueError as error:
            raise ValueError(f"{key}, Versuch {index}: {error}") from error
    no_overlap(intervals)
    counts = Counter(label for label, _ in rows)
    labels = gesture_labels(counts)
    require(all(counts[label] >= MIN_TRIALS for label in labels),
            f"{key}: Mindestens 6 Versuche pro Klasse erforderlich.")
    return {"id": key, "role": role, "profile": config, "intervals": intervals,
            "hashes": hashes, "rows": rows, "counts": dict(counts), "labels": labels}


def no_overlap(intervals):
    ordered = sorted(map(tuple, intervals))
    require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])),
            "Zeitfenster überlappen sich. Separate Aufnahmen und eindeutige UTC-Zeiten verwenden.")


def similarities(model, vector):
    normalized = [(value - center) / scale
                  for value, center, scale in zip(vector, model["mean"], model["scale"])]
    ranked = sorted((math.sqrt(statistics.mean((a - b) ** 2 for a, b in zip(normalized, center))), label)
                    for label, center in model["centers"].items())
    distance, label = ranked[0]
    return label, distance, ranked[1][0] - distance


def classify(model, vector):
    label, distance, margin = similarities(model, vector)
    outside = distance > model["limits"][label]
    ambiguous = margin <= model["margin"]
    if outside or ambiguous:
        return {"label": "uncertain", "reason": "außerhalb der Kalibrierung" if outside else
                "Klassen zu ähnlich", "nearest": label}
    return {"label": label, "reason": "vorläufige Kalibrierung" if model.get("provisional") else
            "innerhalb der Validierungsgrenzen"}


def training_provenance(sessions):
    config = sessions[0]["profile"]
    require(all(s["profile"] == config for s in sessions), "Profile stimmen nicht überein.")
    labels = sessions[0]["labels"]
    require(all(s["labels"] == labels for s in sessions), "Gestenklassen der Sitzungen stimmen nicht überein.")
    ids = [s["id"] for s in sessions]
    require(len(set(ids)) == len(ids), "Eine Sitzungs-ID kommt mehrfach vor.")
    intervals = [interval for s in sessions for interval in s["intervals"]]
    no_overlap(intervals)
    fingerprints = [digest for s in sessions for digest in s["hashes"]]
    require(len(set(fingerprints)) == len(fingerprints), "Rohdatenfenster wurde sitzungsübergreifend kopiert.")
    return {"format": "nelloz-gesture-v1", "profile": config, "used_ids": ids,
            "used_sha256": sorted(fingerprints), "used_intervals": [list(interval) for interval in sorted(intervals)]}


def fit_centers(examples, labels):
    columns = list(zip(*(vector for _, vector in examples)))
    means = [statistics.mean(column) for column in columns]
    scales = [max(0.05, statistics.pstdev(column)) for column in columns]
    centers = {}
    for label in labels:
        rows = [vector for actual, vector in examples if actual == label]
        centers[label] = [(statistics.mean(column) - mean) / scale
                          for column, mean, scale in zip(zip(*rows), means, scales)]
    return {"mean": means, "scale": scales, "centers": centers}


def train(records):
    require(isinstance(records, list) and 4 <= len(records) <= 16,
            "3–15 Trainingssitzungen und genau eine Validierungssitzung laden.")
    return train_sessions([session(value) for value in records])


def train_sessions(sessions):
    roles = Counter(s["role"] for s in sessions)
    require(roles["train"] >= 3 and roles["validation"] == 1 and not roles["test"],
            "Mindestens 3 Trainingssitzungen, genau 1 Validierung, keine Testsitzung für Training.")
    provenance = training_provenance(sessions)
    labels = sessions[0]["labels"]
    train_rows = [row for s in sessions if s["role"] == "train" for row in s["rows"]]
    valid_rows = next(s["rows"] for s in sessions if s["role"] == "validation")
    model = {**provenance, **fit_centers(train_rows, labels)}
    distances = {label: [] for label in labels}
    margins = []
    for expected, vector in valid_rows:
        predicted, distance, margin = similarities(model, vector)
        if predicted == expected and margin > 0:
            distances[expected].append(distance)
            margins.append(margin)
    require(all(len(distances[label]) >= 3 for label in labels),
            "Validierung: Mindestens drei korrekt unterscheidbare Versuche pro Klasse fehlen. "
            "Sitz/Sensoren prüfen und zusätzliche unabhängige Sitzungen erfassen.")
    model["limits"] = {label: max(distances[label]) + 0.05 for label in labels}
    model["margin"] = min(margins) * 0.5
    return model, report(model, valid_rows)


def train_provisional(sessions):
    """Fit real band data now and estimate rejection limits from held-out trials."""
    require(1 <= len(sessions) <= 3 and all(s["role"] == "train" and s["labels"] == LABELS and
            s["profile"]["source"] in (BAND_PROFILE, BAND_TAP_PROFILE) and s["profile"]["sample_hz"] == BAND_HZ and
            len(s["profile"]["channels"]) == 8 for s in sessions),
            "Für den ersten Modellstand sind echte Bandaufnahmen aller fünf Klassen erforderlich.")
    provenance = training_provenance(sessions)
    folds = [[] for _ in range(4)]
    for data in sessions:
        counts = Counter()
        for label, vector in data["rows"]:
            folds[counts[label] % len(folds)].append((label, vector))
            counts[label] += 1
    distances = {label: [] for label in LABELS}
    margins = []
    for index, held_out in enumerate(folds):
        examples = [row for other, fold in enumerate(folds) if other != index for row in fold]
        candidate = fit_centers(examples, LABELS)
        for expected, vector in held_out:
            predicted, distance, margin = similarities(candidate, vector)
            if predicted == expected and margin > 0:
                distances[expected].append(distance)
                margins.append(margin)
    # A class with fewer than three held-out matches stays effectively unavailable.
    limits = {label: max(matches) + 0.05 if len(matches) >= 3 else 1e-9
              for label, matches in distances.items()}
    return {**provenance, **fit_centers([row for fold in folds for row in fold], LABELS),
            "provisional": True, "limits": limits, "margin": max(0.05, min(margins, default=0.1) / 2)}


def load_model(value):
    m = obj(value)
    require(m.get("format") == "nelloz-gesture-v1", "Nelloz-Modell im JSON-Format v1 erwartet.")
    config = profile(m.get("profile"))
    tap = config["source"] == BAND_TAP_PROFILE
    dim = (6 if tap else 2) * len(config["channels"])
    provisional = m.get("provisional", False)
    band_profile = config["source"] in (BAND_PROFILE, BAND_TAP_PROFILE) and config["sample_hz"] == BAND_HZ and len(config["channels"]) == 8
    require(type(provisional) is bool and (not provisional or band_profile),
            "Vorläufige Modelle benötigen echte Banddaten.")
    result = {"format": m["format"], "profile": config}
    if provisional:
        result["provisional"] = True
    for key in ("mean", "scale", "centers", "limits", "margin", "used_ids", "used_sha256", "used_intervals"):
        require(key in m, f"Modellfeld fehlt: {key}.")
    for key in ("mean", "scale"):
        require(isinstance(m[key], list) and len(m[key]) == dim, "Modellvektor hat falsche Länge.")
        result[key] = [number(x) for x in m[key]]
    require(all(x >= 0.05 for x in result["scale"]), "Ungültige Modellskala.")
    result["centers"], result["limits"] = {}, {}
    require(isinstance(m["centers"], dict) and isinstance(m["limits"], dict), "Klassenparameter fehlen.")
    labels = gesture_labels(m["centers"])
    require(set(m["limits"]) == set(labels), "Klassenparameter stimmen nicht überein.")
    for label in labels:
        center = m["centers"].get(label)
        require(isinstance(center, list) and len(center) == dim, "Ungültiger Klassenmittelpunkt.")
        result["centers"][label] = [number(x) for x in center]
        result["limits"][label] = number(m["limits"].get(label))
    result["margin"] = number(m["margin"])
    require(result["margin"] >= 0 and all(x > 0 for x in result["limits"].values()),
            "Ungültige Ablehnungsschwellen.")
    min_sessions, max_sessions = (1, 3) if provisional else (4, 16)
    require(isinstance(m["used_ids"], list) and min_sessions <= len(m["used_ids"]) <= max_sessions,
            "Sitzungsnachweis fehlt.")
    result["used_ids"] = [identifier(v) for v in m["used_ids"]]
    require(len(set(result["used_ids"])) == len(result["used_ids"]), "Doppelte Sitzungs-ID im Modell.")
    hashes, intervals = m["used_sha256"], m["used_intervals"]
    maximum = len(m["used_ids"]) * len(LABELS) * TAP_REPETITIONS if tap else 1440
    require(isinstance(hashes, list) and isinstance(intervals, list)
            and len(m["used_ids"]) * MIN_TRIALS * len(labels) <= len(hashes) == len(intervals) <= maximum,
            "Fensternachweis fehlt oder ist unvollständig.")
    require(all(isinstance(v, str) and DIGEST.fullmatch(v) for v in hashes)
            and len(set(hashes)) == len(hashes), "Ungültiger Fensternachweis.")
    for interval in intervals:
        require(isinstance(interval, list) and len(interval) == 2 and
                all(type(t) is int and 1 <= t <= 8_000_000_001_000 for t in interval) and interval[0] < interval[1],
                "Ungültiger Zeitnachweis.")
    no_overlap(intervals)
    result["used_sha256"], result["used_intervals"] = hashes, intervals
    return result


def report(model, rows):
    labels = tuple(model["centers"])
    matrix = {actual: dict.fromkeys((*labels, "uncertain"), 0) for actual in labels}
    for actual, vector in rows:
        matrix[actual][classify(model, vector)["label"]] += 1
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(row[label] for row in matrix.values())
        per_class[label] = {"support": support, "precision": tp / predicted if predicted else None,
                            "recall": tp / support}
    total = len(rows)
    accepted = total - sum(row["uncertain"] for row in matrix.values())
    return {"matrix": matrix, "per_class": per_class, "total": total, "accepted": accepted,
            "accuracy": sum(matrix[label][label] for label in labels) / total,
            "balanced_accuracy": statistics.mean(v["recall"] for v in per_class.values()),
            "rest_false_activation": sum(matrix["rest"][label] for label in labels if label != "rest")
            / per_class["rest"]["support"]}


def test(model, raw):
    model = load_model(model)
    data = session(raw)
    require(data["role"] == "test", "Eine neu aufgenommene Sitzung mit Rolle test laden.")
    require(data["profile"] == model["profile"], "Testsitzung hat ein anderes Messprofil.")
    require(data["labels"] == tuple(model["centers"]), "Testsitzung hat andere Gestenklassen.")
    require(data["id"] not in model["used_ids"], "Diese Sitzung wurde bereits für Training/Validierung verwendet.")
    require(not set(model["used_sha256"]).intersection(data["hashes"]), "Testsitzung enthält bekannte Messfenster.")
    no_overlap([*model["used_intervals"], *data["intervals"]])
    return report(model, data["rows"])


def practice(model, raw):
    model = load_model(model)
    raw = obj(raw)
    require(type(raw.get("v")) is int and raw["v"] == 1, "Übungsfenster im Format v1 erwartet.")
    require(profile(raw.get("profile")) == model["profile"], "Übungsfenster hat ein anderes Messprofil.")
    vector, _ = features(raw.get("samples"), model["profile"])
    return classify(model, vector)


def demo_session(index, role, labels=LEGACY_LABELS):
    rng = random.Random(5100 + index)
    config = {"source": SYNTHETIC_PROFILE, "synthetic": True, "sample_hz": 40, "channels": ["A", "B", "C"]}
    trials = []
    amplitudes = {"rest": (0.1, 0.12, 0.11), "index": (1.5, 0.35, 0.6), "middle": (0.35, 1.5, 0.6),
                  "ring": (0.28, 0.45, 1.8), "little": (1.4, 1.3, 0.20)}
    gestures = list(labels) * 8
    rng.shuffle(gestures)
    for i, label in enumerate(gestures):
        scale = rng.uniform(0.85, 1.15)
        samples = [[round(rng.gauss(0, amplitude * scale), 7) for amplitude in amplitudes[label]]
                   for _ in range(20)]
        trials.append({"trial_id": f"demo-{i+1}", "label": label,
                       "start_ms": 1_700_000_000_000 + index * 600_000 + i * 5000, "samples": samples})
    return {"v": 1, "session_id": f"demo-{index}", "role": role, "profile": config, "trials": trials}
