import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from .model import Model


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "artifacts" / "context-v1" / "model.json"
GENERALIZED_MODEL = ROOT / "artifacts" / "context-v2" / "model.json"
ROBUST_MODEL = ROOT / "artifacts" / "context-v3" / "model.json"
CURRENT = ROOT / ".context" / "models"
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,62}\Z")


def safe_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                   encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def version_path(directory, version):
    if not VERSION.fullmatch(version):
        raise ValueError("Invalid version name")
    return Path(directory) / version


def metadata(directory):
    record = Path(directory) / "versions.json"
    return json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {"active": None, "history": []}


def import_model(directory, version, source, report=None):
    Model.load(source)
    directory = Path(directory)
    folder = version_path(directory, version)
    folder.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copyfile(source, folder / "model.json")
        if report:
            data = json.loads(Path(report).read_text(encoding="utf-8"))
            safe_json(folder / "report.json", data)
        safe_json(folder / "manifest.json", {"sha256": digest(folder / "model.json"), "deployment": "shadow"})
    except (OSError, ValueError):
        for name in ("model.json", "report.json", "manifest.json", "report.json.tmp", "manifest.json.tmp"):
            (folder / name).unlink(missing_ok=True)
        folder.rmdir()
        raise
    return folder / "model.json"


def activate(directory, version):
    folder = version_path(directory, version)
    path = folder / "model.json"
    Model.load(path)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if digest(path) != manifest["sha256"]:
        raise ValueError("Version failed its integrity check")
    state = metadata(directory)
    if state["active"] != version:
        state["history"].append(state["active"])
        state["active"] = version
        safe_json(Path(directory) / "versions.json", state)
    return path


def resolve_model(directory):
    selection = metadata(directory)["active"]
    if selection is None:
        return None
    folder = version_path(directory, selection)
    path = folder / "model.json"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if digest(path) != manifest["sha256"]:
        raise ValueError("Active model failed its integrity check")
    return path


def bundled_model():
    if ROBUST_MODEL.is_file():
        return ROBUST_MODEL
    return GENERALIZED_MODEL if GENERALIZED_MODEL.is_file() else DEFAULT_MODEL


def rollback(directory):
    state = metadata(directory)
    if not state["history"]:
        raise ValueError("No previous model version")
    previous = state["history"].pop()
    if previous is not None:
        folder = version_path(directory, previous)
        old = folder / "model.json"
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if digest(old) != manifest["sha256"]:
            raise ValueError("Previous model failed its integrity check")
    state["active"] = previous
    safe_json(Path(directory) / "versions.json", state)
    return previous


def qualified(path):
    file = Path(path).parent / "qualification.json"
    if not file.is_file():
        return False
    result = json.loads(file.read_text(encoding="utf-8"))
    return (result.get("sha256") == digest(path) and result.get("real_band") is True
            and result.get("scroll_precision_95pct_lower", 0) >= .99
            and result.get("regression_check") is True)
