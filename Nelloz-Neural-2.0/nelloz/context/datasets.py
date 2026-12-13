"""Reproducible, text-free conversion of the pinned Reduced A11y-CUA desktop logs."""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from .schema import Action, Context, Gesture, Sample, bounded, category_for, normalize_context, normalize_gesture


SOURCE = "berkeley-hci/Reduced-A11y-CUA"
REVISION = "26ee1103f74436cb7051543ba65d0c57902c0eb6"
LICENSE = "CC-BY-4.0"
HOST = "https://huggingface.co"
LOG_PATH = re.compile(r"(?:BLVU/BLVU[1-8]|SU/SU[1-8])/\d+/\d+_[^/]+\.exe\.json\Z", re.I)
ROLE_MAP = {
    "window": "window", "document": "document", "edit": "edit", "button": "button",
    "hyperlink": "link", "list": "list", "tree": "list", "listitem": "item",
    "dataitem": "item", "treeitem": "item", "tabitem": "tab", "tab": "tab",
    "menubar": "menu", "menu": "menu", "menuitem": "menu", "slider": "slider",
    "checkbox": "check", "radiobutton": "check", "image": "image", "text": "text", "pane": "pane",
}
SHORTCUTS = {
    "ctrl+c": Action.COPY, "ctrl+v": Action.PASTE, "ctrl+x": Action.CUT,
    "ctrl+z": Action.UNDO, "ctrl+y": Action.REDO, "ctrl+shift+z": Action.REDO,
    "ctrl+a": Action.SELECT, "ctrl+o": Action.OPEN, "alt+f4": Action.CLOSE,
    "ctrl+w": Action.CLOSE, "ctrl+f": Action.SEARCH, "ctrl+s": Action.SAVE,
    "ctrl+tab": Action.SWITCH_TAB, "ctrl+shift+tab": Action.SWITCH_TAB,
    "alt+tab": Action.SWITCH_APPLICATION, "ctrl+=": Action.ZOOM, "ctrl+-": Action.ZOOM,
    "alt+left": Action.NAVIGATION, "alt+right": Action.NAVIGATION,
}


def opaque(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def role_for(value):
    if not isinstance(value, str):
        return "unknown"
    return ROLE_MAP.get(value.casefold().replace(" ", "").removesuffix("control"), "unknown")


def get_json(url, max_bytes):
    for attempt in range(5):
        try:
            request = Request(url, headers={"User-Agent": "NellozNeural/2.0 (CC-BY-4.0 data import)"})
            with urlopen(request, timeout=16) as response:
                body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ValueError("Source exceeded the declared download limit")
            return json.loads(body)
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(.15 * (2 ** attempt))


def interaction_label(event):
    kind = event.get("type")
    key = event.get("key")
    if kind == "scroll":
        return Action.SCROLL, "observed"
    if kind == "hotkey":
        action = SHORTCUTS.get(str(event.get("combo", "")).casefold().replace(" ", ""))
        if action:
            return action, "inferred"
    if kind == "key_press" and isinstance(key, str) and not event.get("modifiers"):
        key = key.casefold()
        if key in {"left", "right", "up", "down", "tab", "home", "end"}:
            return Action.NAVIGATION, "observed"
        if key in {"pageup", "pagedown", "page_up", "page_down"}:
            return Action.SCROLL, "inferred"
        if key in {"escape", "esc"}:
            return Action.CANCEL, "inferred"
        if key in {"enter", "return"}:
            return Action.CONFIRM, "inferred"
    if kind in {"mouse_move", "mouse_up"}:
        return Action.NONE, "observed"
    return None, None


def extract_state(row):
    win = row.get("window") or {}
    focus = row.get("element_under_keyboard_focus") or {}
    hover = row.get("element_under_cursor") or {}
    fr, hr = role_for(focus.get("control_type")), role_for(hover.get("control_type"))
    rect, point = win.get("bounds") or {}, row.get("cursor_position")
    x = y = None
    if isinstance(point, list) and len(point) == 2:
        try:
            left, top = rect["left"], rect["top"]
            x = bounded((point[0] - left) / (rect["right"] - left))
            y = bounded((point[1] - top) / (rect["bottom"] - top))
        except (KeyError, ArithmeticError, TypeError):
            pass
    app = win.get("application")
    return (Context(category_for(fr, ()), fr, hr, mode="desktop",
                    menu=True if fr == "menu" else None, dialog=True if fr == "dialog" else None,
                    accessibility=fr != "unknown" or hr != "unknown", cursor_x=x, cursor_y=y),
            opaque(app.casefold()) if isinstance(app, str) and app else "")


def convert_session(session, files):
    rows = []
    for raw in files:
        for row in raw:
            if not isinstance(row, dict):
                continue
            stamp = row.get("timestamp")
            event = row.get("event")
            if not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or not isinstance(event, dict):
                continue
            rows.append((stamp, row))
    rows.sort(key=lambda pair: pair[0])
    start = rows[0][0] if rows else 0
    previous = None
    history = deque(maxlen=5)
    last_action = None
    negatives = -math.inf
    seen = set()
    user = "/".join(session.split("/")[:2])
    for stamp, row in rows:
        target, quality = interaction_label(row["event"])
        if (previous is not None and 0 < stamp - previous[0] <= 3 and target is not None
                and (target != Action.NONE or stamp - negatives >= .5)):
            context, app = previous[1:]
            fingerprint = stamp, target, context, app
            if fingerprint not in seen and context.accessibility:
                seen.add(fingerprint)
                yield Sample(replace(context, interaction_history=tuple(history),
                                     elapsed=bounded(stamp - last_action, 0, 5) if last_action is not None else None),
                             Gesture(), target, opaque(session), SOURCE, quality,
                             round(stamp - start, 4), opaque(user), app)
                if target == Action.NONE:
                    negatives = stamp
        if target is not None and target != Action.NONE:
            history.append(target.value)
            last_action = stamp
        previous = (stamp, *extract_state(row))


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".tmp")
    with part.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    part.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            yield Sample(normalize_context(row["context"]), normalize_gesture(row["gesture"]), Action(row["target"]),
                         str(row["session_id"]), str(row["source_dataset"]), str(row["label_quality"]),
                         float(row["timestamp"]), str(row.get("user_id", "")), str(row.get("app_id", "")))


def convert_structured(source, destination, name, license_name):
    """Import an explicitly licensed structured source through the same whitelist."""
    if license_name not in {"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause"}:
        raise ValueError("A supported commercial-use-compatible data license is required.")
    if not re.fullmatch(r"[a-zA-Z0-9._/-]{2,100}", name):
        raise ValueError("Use a short identifier for the dataset.")
    seen = set()
    skipped = 0

    def rows():
        nonlocal skipped
        with Path(source).open(encoding="utf-8") as incoming:
            for line in incoming:
                try:
                    row = json.loads(line)
                    if not isinstance(row["session_id"], str) or not row["session_id"]:
                        raise ValueError("Missing session")
                    stamp = float(row["timestamp"])
                    if not math.isfinite(stamp):
                        raise ValueError("Invalid timestamp")
                    context = normalize_context(row.get("context", row.get("context_features", {})))
                    target = Action(row.get("target", row.get("target_action")))
                    # Third-party files cannot claim a confirmed local band recording.
                    signal = row.get("gesture", row.get("gesture_embedding", {}))
                    gesture = normalize_gesture(signal) if isinstance(signal, dict) and signal.get("source") == "synthetic" else Gesture()
                    session = opaque(name + "/" + row["session_id"])
                    quality = "observed" if row.get("label_quality") == "observed" else "inferred"
                    sample = Sample(context, gesture, target, session, name, quality, stamp,
                                    opaque(name + "/" + row["user_id"]) if row.get("user_id") else "",
                                    opaque(name + "/" + row["app_id"]) if row.get("app_id") else "")
                except (KeyError, AttributeError, ValueError, TypeError):
                    skipped += 1
                    continue
                if sample not in seen:
                    seen.add(sample)
                    yield sample

    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError("Use a different output file.")
    write_jsonl(destination, rows())
    return {"source": name, "license": license_name, "examples": len(seen), "invalid_rows": skipped}


def available_logs():
    meta = get_json(f"{HOST}/api/datasets/{SOURCE}/revision/{REVISION}?blobs=true", 16 * 1024**2)
    if meta.get("sha") != REVISION or (meta.get("cardData") or {}).get("license") != "cc-by-4.0":
        raise ValueError("Unexpected revision or dataset license")
    groups = defaultdict(list)
    for item in meta["siblings"]:
        name = item["rfilename"]
        if LOG_PATH.fullmatch(name) and 0 < item.get("size", 0) <= 2_000_000:
            groups[name.rsplit("/", 1)[0]].append(name)
    return groups


def import_public(output, *, max_sessions=None, freeze=None, workers=12, progress=print):
    groups = available_logs()
    sessions = sorted(groups, key=opaque)
    if freeze is not None:
        if freeze.get("source") != SOURCE or freeze.get("revision") != REVISION or max_sessions is not None:
            raise ValueError("Frozen manifest does not match the pinned dataset or session options.")
        expected = set(freeze["retained_session_keys"])
        sessions = [session for session in sessions if opaque(session) in expected]
        if len(sessions) != len(expected):
            raise ValueError("Frozen session IDs are missing in the dataset index.")
    if max_sessions is not None:
        sessions = sessions[:max_sessions]
    cache = Path(output).parent / ("reduced-" + REVISION[:10])
    cache.mkdir(parents=True, exist_ok=True)

    def convert(session):
        target = cache / (opaque(session) + ".jsonl")
        if target.is_file():
            return target, 0
        records = []
        failures = 0
        for name in sorted(groups[session]):
            try:
                try:
                    raw = get_json(f"{HOST}/datasets/{SOURCE}/resolve/{REVISION}/{quote(name)}", 2_000_000)
                except (OSError, ValueError):
                    raw = get_json(f"{HOST}/datasets/{SOURCE}/raw/{REVISION}/{quote(name)}", 2_000_000)
                if not isinstance(raw, list):
                    raise ValueError("Unsupported desktop trace")
                records.append(raw)
            except (OSError, ValueError):
                failures += 1
        if failures:
            return None, failures  # Preserve only complete sessions.
        write_jsonl(target, convert_session(session, records))
        return target, 0

    paths = []
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (path, skipped) in enumerate(pool.map(convert, sessions), 1):
            if path is not None:
                paths.append(path)
            failures += skipped
            if i % 25 == 0:
                progress(f"{i}/{len(sessions)} sessions inspected; {len(paths)} complete.")
    if not paths:
        raise RuntimeError("No complete public sessions were available.")
    if freeze is not None and len(paths) != len(sessions):
        raise RuntimeError("Frozen import is incomplete. Retry to recover the missing sessions.")
    counts = Counter()

    def merged():
        for path in paths:
            for sample in read_jsonl(path):
                counts[sample.target.value] += 1
                yield sample

    frozen_out = Path(output).with_suffix(".verify.jsonl") if freeze is not None else Path(output)
    write_jsonl(frozen_out, merged())
    with frozen_out.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if freeze is not None:
        if checksum != freeze["sha256"]:
            frozen_out.unlink()
            raise RuntimeError("Frozen data checksum mismatch.")
        frozen_out.replace(output)
    return {"source": SOURCE, "revision": REVISION, "license": LICENSE, "attempted_sessions": len(sessions),
            "complete_sessions": len(paths), "failed_files": failures, "classes": dict(counts),
            "examples": sum(counts.values()), "gesture_source": "missing",
            "retained_session_keys": [p.stem for p in paths], "sha256": checksum}
