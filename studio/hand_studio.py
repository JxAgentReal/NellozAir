"""Record loss-free, explicitly confirmed training attempts and commanded intent."""

from collections import Counter
import json
from pathlib import Path
import re
from threading import Lock
from time import time
from uuid import UUID, uuid4

from studio_model import BAND_HZ, integer, obj, require


PRE_MS = 400
STEPS = {
    "count": ("Kleiner Finger", "Ringfinger dazu", "Mittelfinger dazu"),
    "little-ring": ("Kleiner Finger an den Daumen", "Ringfinger an den Daumen"),
    "desktop-sequence": ("Klein", "Ring", "Mitte", "Zeige", "Klein"),
    "dictation": ("Daumen links", "Daumen rechts", "Daumen links"),
    "game-toggle": ("Daumen runter", "Daumen hoch", "Daumen runter"),
    "copy-paste": ("Faust", "Zur Zielposition wechseln", "Hand ganz öffnen"),
}
CATALOG = {}


def add(group, rows):
    for key, title, action, milliseconds in rows:
        CATALOG[key] = {"id": key, "group": group, "title": title, "intent": action,
                        "window_ms": milliseconds, "steps": STEPS.get(key, ())}


add("Maus, Scrollen und Enter", (
    ("pointer", "Zeiger mit lockerem Unterarm bewegen", "pointer", 2800),
    ("left-click", "Handfläche unten: Daumen und Zeigefinger kurz zusammen", "left-click", 2100),
    ("right-click", "Handfläche oben: Daumen und Zeigefinger kurz zusammen", "right-click", 2100),
    ("drag", "Daumen und Zeigefinger halten, bewegen, dann lösen", "drag", 3300),
    ("scroll-up", "Daumen am Zeigefinger nach oben streichen", "scroll-up", 2400),
    ("scroll-down", "Daumen am Zeigefinger nach unten streichen", "scroll-down", 2400),
    ("scroll-arm-up", "Handfläche oben: Zeigefinger greifen und Unterarm heben", "scroll-up", 2800),
    ("scroll-arm-down", "Handfläche oben: Zeigefinger greifen und Unterarm senken", "scroll-down", 2800),
    ("middle-click", "Daumen und Mittelfinger einmal kurz zusammen", "middle-contact", 2100),
    ("enter", "Daumen und Mittelfinger etwa eine Sekunde zusammenhalten", "enter", 3000),
))
add("Faust und Bearbeiten", (
    ("fist", "Faust vollständig schließen", "copy", 2400),
    ("open", "Ganze Hand bewusst öffnen", "paste", 2400),
    ("copy-carry", "Faust mit freiem Zeigefinger und Daumen halten", None, 2600),
    ("copy-paste", "Faust schließen, zum Ziel wechseln, Hand öffnen", "copy-paste", 4500),
    ("peace", "Peace-Zeichen kurz halten", "cut", 2400),
    ("snap", "Einmal mit dem Mittelfinger schnipsen", "undo", 2100),
    ("point", "Mit dem Zeigefinger ruhig auf das Ziel zeigen", "select", 2400),
    ("middle-double", "Zwei kurze Mittelfingertipps für Bearbeiten", "edit-menu", 2400),
))
add("Befehle und Fingerfolgen", (
    ("count", "Kleinen Finger, Ringfinger, Mittelfinger nacheinander öffnen", "screenshot", 3800),
    ("count-one", "Eins halten: kleiner Finger offen", None, 2400),
    ("count-two", "Zwei halten: kleiner Finger und Ringfinger offen", None, 2400),
    ("count-three", "Drei halten: kleiner Finger, Ringfinger und Mittelfinger offen", None, 2400),
    ("count-reverse", "Drei, zwei, eins rückwärts, ohne Screenshot", None, 3800),
    ("count-incomplete", "Eins und zwei, dann aufhören", None, 3300),
    ("little", "Kleinen Finger einmal an den Daumen tippen", "fullscreen", 2100),
    ("ring", "Ringfinger einmal an den Daumen tippen", None, 2100),
    ("little-ring", "Kleinen Finger, dann Ringfinger an den Daumen tippen", "window-next", 2800),
    ("four-contact", "Alle vier Finger am Daumen kurz halten", "window-close", 2900),
    ("desktop-sequence", "Klein, Ring, Mitte, Zeige, Klein an den Daumen tippen", "desktop", 3600),
    ("wiggle", "Ungeduldig mit den Fingern wackeln", "app-next", 2600),
    ("knob-left", "Türknauf greifen und gegen den Uhrzeigersinn drehen", "volume-down", 3300),
    ("knob-right", "Türknauf greifen und im Uhrzeigersinn drehen", "volume-up", 3300),
    ("zoom-in", "Handfläche oben: mit den Fingern heranwinken", "zoom-in", 2800),
    ("zoom-out", "Handfläche oben: Gegenbewegung zum Herauszoomen", "zoom-out", 2800),
))
add("Modi und Gegenbeispiele", (
    ("thumb-left", "Mit dem Daumen nach links wischen", "thumb-left", 2200),
    ("thumb-right", "Mit dem Daumen nach rechts wischen", "thumb-right", 2200),
    ("thumb-up", "Mit dem Daumen nach oben wischen", "thumb-up", 2200),
    ("thumb-down", "Mit dem Daumen nach unten wischen", "thumb-down", 2200),
    ("thumb-double", "Daumen-Doppeltipp für die Gestentastatur", "keyboard-toggle", 2400),
    ("keyboard-space", "In der Tastatur: Daumen nach links für Leertaste", "keyboard-space", 2200),
    ("keyboard-backspace", "In der Tastatur: Daumen nach rechts für Rücktaste", "keyboard-backspace", 2200),
    ("keyboard-press", "In der Tastatur: Daumen und Zeigefinger drücken die gewählte Taste", "keyboard-press", 2400),
    ("keyboard-return", "In der Tastatur: kurzer Mittelfingertipp für die Enter-Auswahl", "keyboard-return", 2200),
    ("dictation", "Daumen links, rechts, links für Diktat", "dictation", 3000),
    ("game-toggle", "Daumen runter, hoch, runter für Spielmodus", "game-toggle", 3000),
    ("game-movement", "Daumen und Mittelfinger halten, Unterarm für WASD neigen", "game-movement", 3300),
    ("rest", "Hand locker lassen und ruhig halten", None, 2600),
    ("everyday", "Normal tippen, greifen oder umsetzen, ohne Befehl", None, 4400),
    ("lookalike-snap", "Mittelfinger mit dem Daumen berühren, ohne zu schnipsen", None, 2600),
    ("lookalike-count", "Beim Umgreifen mehrere Finger bewegen, ohne zu zählen", None, 3400),
    ("lookalike-fist", "Gegenstand greifen oder auf die Hand stützen, ohne zu kopieren", None, 3400),
))
add("Bearbeitungsmenü", tuple(
    ("edit-" + key, "Im Bearbeitungsmenü: " + title, key, 3300)
    for key, title in (
        ("copy", "rechts, rechts, links"), ("paste", "rechts, rechts, Mitte"),
        ("cut", "rechts, links, rechts"), ("select-all", "rechts, links, links"),
        ("undo", "links, rechts, links"), ("redo", "links, rechts, rechts"),
        ("cut-next-fist", "rechts, links, Mitte"), ("context-menu", "rechts, Mitte, rechts"),
    )
))

DECISIONS = Lock()
DRAFT_ID = re.compile(r"[a-f0-9]{32}")


def events_for(capture, session, start_ms, end_ms):
    path = capture.path / f"{session}.events.jsonl"
    if not path.is_file():
        return []
    events = []
    with path.open("rb") as stream:
        if path.stat().st_size > 4_000_000:
            stream.seek(-4_000_000, 2)
            stream.readline()
        for line in stream:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if start_ms <= row["host_received_unix_ms"] <= end_ms:
                events.append(row)
    return events


def signal_quality(samples):
    channels = tuple(zip(*samples, strict=True))
    extrema = [(min(channel), max(channel)) for channel in channels]
    stuck = [i + 1 for i, (low, high) in enumerate(extrema) if high - low <= 1]
    clipping = [sum(value in (0, 65535) for value in channel) / len(samples) for channel in channels]
    require(not stuck, "Ein oder mehrere EMG-Kanäle liefern kein brauchbares Signal. Band neu anlegen.")
    peak = max(clipping)
    if peak > .01:
        percent = f"{100 * peak:.2f}".replace(".", ",")
        raise ValueError(f"EMG-Kanal {clipping.index(peak)+1} übersteuert ({percent} %, Grenze 1 %). Versuch wiederholen.")
    return {"packet_continuity": "checked", "clipped_fraction_by_channel": clipping,
            "channel_range": [high - low for low, high in extrema]}


def save_attempt(directory, capture, data):
    data = obj(data)
    role, gesture = data.get("role"), data.get("gesture")
    require(role in ("train", "check") and isinstance(gesture, str) and gesture in CATALOG,
            "Ungültige Handgestenaufnahme.")
    round_id = data.get("round")
    require(isinstance(round_id, str) and len(round_id) == 36, "Ungültige Trainingsrunde.")
    try:
        require(str(UUID(round_id)) == round_id, "Ungültige Trainingsrunde.")
    except ValueError as error:
        raise ValueError("Ungültige Trainingsrunde.") from error
    spec = CATALOG[gesture]
    cue = integer(data.get("cue_ms"), 1, 8_000_000_000_000, "Ungültige Zeitmarke.")
    start_ms = cue - PRE_MS
    end_ms = start_ms + spec["window_ms"]
    now = round(time() * 1000)
    require(now - 12_000 <= start_ms and end_ms <= now, "Das angeforderte Messfenster ist noch nicht verfügbar.")
    samples, timing = capture.labeled_window(start_ms, spec["window_ms"] * BAND_HZ // 1000)
    quality = signal_quality(samples)
    events = events_for(capture, timing["capture_session"], start_ms, end_ms)
    kinds = Counter(row["event"]["type"] for row in events)
    payload = {"version": 2, "role": role, "gesture": gesture, "round": round_id, "hand": "right",
               "sample_rate": BAND_HZ, "start_ms": start_ms, "cue_ms": cue, "end_ms": end_ms,
               "intent": spec["intent"], "prompt_steps": spec["steps"], "label_source": "studio_prompt",
               "timing": timing, "signal_quality": quality, "event_counts": dict(kinds),
               "band_events": events, "samples": samples}
    pending = Path(directory) / "hand" / "pending"
    pending.mkdir(exist_ok=True, parents=True)
    identifier = uuid4().hex
    with (pending / f"{identifier}.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
    return {"attempt": identifier, "sample_count": len(samples), "event_counts": dict(kinds)}


def decide_attempt(directory, data):
    data = obj(data)
    identifier, confirm = data.get("attempt"), data.get("confirm")
    require(isinstance(identifier, str) and DRAFT_ID.fullmatch(identifier) and type(confirm) is bool,
            "Ungültige Bestätigung.")
    target = Path(directory) / "hand"
    pending = target / "pending" / f"{identifier}.json"
    path = target / f"{identifier}.json"
    with DECISIONS:
        if confirm and path.is_file():
            return {"saved": True}
        require(pending.is_file(), "Der Versuch ist nicht mehr verfügbar.")
        if not confirm:
            pending.unlink()
            return {"saved": False}
        payload = json.loads(pending.read_text(encoding="utf-8"))
        payload["label_source"] = "studio_prompt_user_confirmed"
        payload["confirmed_ms"] = round(time() * 1000)
        temp = pending.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
        temp.replace(path)
        pending.unlink()
    return {"saved": True}
