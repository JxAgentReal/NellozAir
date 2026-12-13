"""Local browser UI. No network access beyond the loopback listener."""
import argparse
from contextlib import ExitStack, contextmanager
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from threading import Lock, Thread
from time import monotonic
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen
from uuid import uuid4
import webbrowser

import studio_model as model
from studio_beat import BeatTraining
from studio_semg import BandCapture, BandRecorder

ROOT = Path(__file__).with_name("studio_web")
ASSETS = {"/": ("index.html", "text/html"), "/ui.css": ("ui.css", "text/css"),
          "/ui.js": ("ui.js", "text/javascript"), "/beat.js": ("beat.js", "text/javascript"), "/fist.js": ("fist.js", "text/javascript")}
MAX_BYTES = 48 * 1024 * 1024
ASSETS.update({"/gestures.js": ("gestures.js", "text/javascript"),
               "/gestures.css": ("gestures.css", "text/css")})


class BluezRecorder:
    def __init__(self, launcher, directory):
        self.launcher = launcher
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.presence = directory / (".studio-" + uuid4().hex)
        self.log = launcher.with_name("fastpath-capture.log")
        self.lock = Lock()
        self.process = None
        self.retry_after = 0
        self.claimed = False

    def renew(self):
        with self.lock:
            self.presence.touch()
            if self.process is not None and self.process.poll() is None:
                return
            if monotonic() < self.retry_after:
                return
            with self.log.open("wb") as stream:
                self.process = subprocess.Popen(
                    [sys.executable, "-B", "-X", "utf8", str(self.launcher),
                     "--capture-dir", str(self.directory), "--presence", str(self.presence)],
                    cwd=self.launcher.parent, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.retry_after = monotonic() + 6

    def status(self):
        with self.lock:
            running = self.process is not None and self.process.poll() is None
            failed = self.process is not None and self.process.poll() not in (0, None)
            stage = "adapter-error" if failed else "adapter" if running else "idle"
            if running:
                markers = (("BlueZ sucht.", "searching"), ("BlueZ hat das Band erkannt.", "connecting"),
                           ("Band authentifiziert.", "recording"),
                           ("Studio: Live-EMG verfügbar.", "recording"))
                with self.log.open("rb") as stream:
                    stream.seek(max(0, self.log.stat().st_size - 8192))
                    lines = stream.read().decode("utf-8", errors="replace")
                if "BlueZ versucht es erneut:" in lines:
                    stage = "searching"
                    lines = lines.rsplit("BlueZ versucht es erneut:", 1)[1]
                last_marker = -1
                for marker, value in markers:
                    position = lines.rfind(marker)
                    if position > last_marker:
                        last_marker, stage = position, value
            return {"recorder": running, "recorder_error": failed, "recorder_stage": stage, "bluez": True}

    def stop(self):
        with self.lock:
            self.claimed = False
            self.presence.unlink(missing_ok=True)


class StudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class LegacyAddress(BaseHTTPRequestHandler):
    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            self.send_error(403)
        elif urlsplit(self.path).path != "/":
            self.send_error(410, "Reload the studio to switch to the current address.")
        else:
            self.send_response(302)
            self.send_header("Location", self.server.destination)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *_):
        pass


@contextmanager
def legacy_address(port, destination):
    if not port:
        yield
        return
    try:
        alias = StudioHTTPServer(("127.0.0.1", port), LegacyAddress)
    except OSError as error:
        print(f"Alte Studio-Adresse noch belegt: {error}", file=sys.stderr)
        yield
        return
    with alias:
        alias.destination = destination
        thread = Thread(target=alias.serve_forever, daemon=True)
        thread.start()
        try:
            yield
        finally:
            alias.shutdown()
            thread.join()


def save_json(path, value, *, replace=False):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        pending = Path(file.name)
    try:
        with pending.open("w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if replace:
            pending.replace(path)
        else:
            os.link(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def demo(labels=model.LABELS):
    records = [model.demo_session(i, "train" if i < 3 else "validation", labels) for i in range(4)]
    trained, validation = model.train(records)
    return {"model": trained, "validation": validation}


def update_provisional_model(server):
    if not server.capture or not server.data_dir:
        return None
    active = server.startup.get("model")
    if active and not active["profile"]["synthetic"] and not active.get("provisional"):
        return None
    entries = [entry for entry in server.startup.get("sessions", [])
               if entry["info"]["role"] == "train" and
               entry["info"]["profile"]["source"] == model.BAND_PROFILE and
               set(entry["info"]["counts"]) == set(model.LABELS)][:3]
    if not entries:
        return None
    ids = [entry["info"]["id"] for entry in entries]
    path = server.data_dir / "provisional-model.json"
    if path.is_file():
        previous = model.load_model(json.loads(path.read_text(encoding="utf-8")))
        if previous.get("provisional") and previous["used_ids"] == ids:
            server.startup["model"] = previous
            return previous
    trained = model.train_provisional([model.session(entry["data"]) for entry in entries])
    save_json(path, trained, replace=True)
    server.startup["model"] = trained
    return trained


def sync_saved_data(server):
    if not server.data_dir:
        return
    active_path = server.data_dir / "active-model.json"
    sessions = sorted((path.stat().st_mtime_ns, path) for path in server.data_dir.glob("*.session.json"))
    active_stamp = active_path.stat().st_mtime_ns if active_path.is_file() else None
    stamp = (active_stamp, sessions)
    if stamp == server.disk_stamp:
        return
    if active_stamp is not None:
        server.startup["model"] = model.load_model(json.loads(active_path.read_text(encoding="utf-8")))
    saved = []
    latest_test = None
    for _, path in reversed(sessions):
        if len(saved) >= 16 and latest_test is not None:
            break
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("role") == "test":
            latest_test = latest_test or raw
        elif len(saved) < 16:
            info = model.session(raw)
            saved.append({"data": raw, "info": {
                key: info[key] for key in ("id", "role", "profile", "counts")}})
    server.startup.update({"sessions": saved, "live_test": latest_test})
    try:
        update_provisional_model(server)
    except (OSError, ValueError, KeyError) as error:
        print(f"Erster Modellstand konnte nicht geladen werden: {error}", file=sys.stderr)
    server.disk_stamp = stamp


def api(route, data, capture=None, data_dir=None):
    model.obj(data)
    if route == "/api/semg-window" and capture:
        return capture.window(data.get("start_ms"))
    if route == "/api/save-session" and data_dir:
        raw = data.get("session")
        parsed = model.session(raw)
        model.require(not parsed["profile"]["synthetic"], "Erwartet eine echte Aufnahme.")
        name = data_dir / (parsed["id"] + ".session.json")
        try:
            save_json(name, raw)
        except FileExistsError:
            model.require(json.loads(name.read_text(encoding="utf-8")) == raw,
                          "Diese Sitzungs-ID wurde bereits für eine andere Aufnahme gespeichert.")
        return {key: parsed[key] for key in ("id", "role", "profile", "counts")}
    if route == "/api/session":
        s = model.session(data.get("session"))
        return {key: s[key] for key in ("id", "role", "profile", "counts")}
    if route == "/api/model":
        return {"model": model.load_model(data.get("model"))}
    if route == "/api/demo":
        return demo(model.LABELS if data.get("all_fingers") is True else model.LEGACY_LABELS)
    if route == "/api/train":
        trained, validation = model.train(data.get("sessions"))
        if data_dir and not trained["profile"]["synthetic"]:
            save_json(data_dir / "active-model.json", trained, replace=True)
        return {"model": trained, "validation": validation}
    if route == "/api/test":
        raw = data.get("session")
        if data.get("demo") is True:
            raw = model.demo_session(4, "test", tuple(model.load_model(data.get("model"))["centers"]))
        return {"report": model.test(data.get("model"), raw), "session_id": raw["session_id"]}
    if route == "/api/practice":
        raw = data.get("window")
        if data.get("demo") is True:
            label = data.get("target")
            labels = tuple(model.load_model(data.get("model"))["centers"])
            model.require(label in labels, "Übungsziel fehlt.")
            session = model.demo_session(5, "test", labels)
            samples = next(x["samples"] for x in session["trials"] if x["label"] == label)
            raw = {"v": 1, "profile": session["profile"], "samples": samples}
        return model.practice(data.get("model"), raw)
    raise LookupError


class Handler(BaseHTTPRequestHandler):
    def expected_host(self):
        return f"127.0.0.1:{self.server.server_port}"

    def write_body(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; "
                         "style-src 'self'; connect-src 'self'; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def respond(self, code, record):
        self.write_body(code, "application/json", json.dumps(record, allow_nan=False).encode("utf-8"))

    def do_GET(self):
        if self.headers.get("Host") != self.expected_host():
            return self.respond(403, {"error": "Studio über die angezeigte lokale Adresse öffnen."})
        url = urlsplit(self.path)
        route = url.path
        if route == "/api/gestures/status":
            from gestures_studio import status
            try:
                model.require(self.server.data_dir and self.server.capture, "Öffne das Studio mit der lokalen Bandkonfiguration.")
                return self.respond(200, status(self.server.data_dir, parse_qs(url.query).get("role", ["train"])[0]))
            except (ValueError, KeyError, TypeError, OSError) as error:
                return self.respond(400, {"error": str(error)})
        if route == "/api/hand-catalog":
            from hand_studio import CATALOG, PRE_MS
            return self.respond(200, {"gestures": list(CATALOG.values()), "pre_ms": PRE_MS})
        if route == "/api/beat-status":
            if not self.server.beat:
                return self.respond(200, {"available": False})
            try:
                round_id = parse_qs(url.query).get("round", [None])[0]
                return self.respond(200, {"available": True, **self.server.beat.progress(round_id)})
            except (OSError, ValueError, KeyError) as error:
                return self.respond(400, {"error": str(error)})
        if route == "/api/startup":
            try:
                with self.server.state_lock:
                    sync_saved_data(self.server)
                    startup = self.server.startup.copy()
            except (OSError, ValueError, KeyError) as error:
                return self.respond(500, {"error": str(error)})
            return self.respond(200, startup)
        if route == "/api/semg-status" and self.server.capture:
            try:
                status = self.server.capture.status()
            except (OSError, ValueError, KeyError, TypeError):
                status = {"live": False}
            if self.server.recorder:
                status.update(self.server.recorder.status())
            return self.respond(200, status)
        if route == "/api/writing-status":
            from writing_studio import recent_scores
            from time import time
            rows = recent_scores(self.server.capture.path) if self.server.capture else []
            status = {"live": bool(rows and 0 <= time() * 1000 - rows[-1][0] < 1800)}
            if isinstance(self.server.recorder, BluezRecorder):
                status.update(self.server.recorder.status())
            return self.respond(200, status)
        if route == "/api/training-profile" and self.server.data_dir:
            import re
            name = parse_qs(url.query).get("name", [""])[0]
            if not re.fullmatch(r"[a-f0-9]{32}\.(faustprofil|handwriting)\.json", name):
                return self.respond(400, {"error": "Ungültiger Profilname."})
            folder = "fist" if name.endswith(".faustprofil.json") else "handwriting"
            profile = self.server.data_dir / folder / name
            if not profile.is_file():
                return self.respond(404, {"error": "Profil fehlt."})
            return self.write_body(200, "application/json", profile.read_bytes())
        asset = ASSETS.get(route)
        if not asset:
            return self.respond(404, {"error": "Seite nicht gefunden."})
        name, mime = asset
        self.write_body(200, mime, (ROOT / name).read_bytes())

    def do_POST(self):
        host = self.expected_host()
        if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
            return self.respond(403, {"error": "Nur Aufrufe des lokalen Studios sind erlaubt."})
        if self.headers.get_content_type() != "application/json":
            return self.respond(415, {"error": "application/json erforderlich."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            model.require(0 < length <= MAX_BYTES, "Import leer oder größer als 48 MiB.")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            route = urlsplit(self.path).path
            if route.startswith("/api/gestures/"):
                from gestures_studio import dispatch
                model.require(self.server.data_dir and self.server.capture, "Die lokale Bandkonfiguration fehlt.")
                result = dispatch(route.removeprefix("/api/gestures/"),
                                                self.server.data_dir, self.server.capture, data,
                                                getattr(self.server.recorder,"renew",None))
                if route=="/api/gestures/finish" and result.get("role")=="blind67" and result["completed"]==5:
                    if isinstance(self.server.recorder,BluezRecorder):
                        self.server.recorder.stop()
                    directory=Path(self.server.data_dir)/"independent"/"frozen67"
                    project=Path(__file__).resolve().parent.parent/"personal-13"
                    try:
                        if not (directory/"score.json").exists():
                            subprocess.run([str(project/".venv/Scripts/python.exe"),"-B",str(project/"frozen67/score.py"),str(directory)],
                                           check=True,timeout=80,creationflags=subprocess.CREATE_NO_WINDOW)
                        result["score"]=json.loads((directory/"score.json").read_bytes())["total"]
                    except (OSError,subprocess.SubprocessError,ValueError) as exc:
                        print("Blindtest",exc,file=sys.stderr)
                return self.respond(200,result)
            if route == "/api/studio-release" and isinstance(self.server.recorder, BluezRecorder):
                self.server.recorder.stop()
                return self.respond(200, {"released":True})
            if route in ("/api/studio-capture-start", "/api/band-start") and isinstance(self.server.recorder, BluezRecorder):
                if route=="/api/band-start" or data.get("claim") is True:
                    self.server.recorder.claimed=True
                if self.server.recorder.claimed:
                    self.server.recorder.renew()
                return self.respond(200, self.server.recorder.status())
            if route == "/api/writing-save" and self.server.capture and self.server.data_dir:
                from writing_studio import save_session
                return self.respond(200, save_session(self.server.capture.path, self.server.data_dir, model.obj(data)))
            if route == "/api/fist-window" and self.server.capture:
                stamp = model.integer(data.get("ms"), 1, 8_000_000_000_000, "Ungültige Zeitmarke.")
                return self.respond(200, self.server.capture.window(stamp))
            if route == "/api/fist-save" and self.server.capture and self.server.data_dir:
                from uuid import uuid4
                from fist_studio import save_round
                return self.respond(200, save_round(self.server.data_dir, data, uuid4().hex))
            if route == "/api/hand-attempt" and self.server.capture and self.server.data_dir:
                from hand_studio import save_attempt
                return self.respond(200, save_attempt(self.server.data_dir, self.server.capture, data))
            if route == "/api/hand-decision" and self.server.data_dir:
                from hand_studio import decide_attempt
                return self.respond(200, decide_attempt(self.server.data_dir, data))
            if route == "/api/beat-phrase" and self.server.beat:
                return self.respond(200, self.server.beat.record(model.obj(data)))
            if self.server.recorder and route in ("/api/band-start", "/api/band-stop"):
                if route == "/api/band-start":
                    self.server.recorder.start()
                else:
                    self.server.recorder.stop()
                return self.respond(200, self.server.recorder.status())
            result = api(route, data, self.server.capture, self.server.data_dir)
            if route in ("/api/save-session", "/api/train"):
                with self.server.state_lock:
                    if route == "/api/save-session":
                        raw = data["session"]
                        if result["role"] == "test":
                            self.server.startup["live_test"] = raw
                        else:
                            saved = [entry for entry in self.server.startup.get("sessions", [])
                                     if entry["info"]["id"] != result["id"]]
                            self.server.startup["sessions"] = [{"data": raw, "info": result}, *saved][:16]
                            early_model = update_provisional_model(self.server) if result["role"] == "train" else None
                            if early_model:
                                result = {**result, "active_model": early_model}
                    elif self.server.data_dir and not result["model"]["profile"]["synthetic"]:
                        self.server.startup.update(result)
        except LookupError:
            return self.respond(404, {"error": "Aktion nicht gefunden."})
        except (ValueError, RecursionError, KeyError, TypeError, OSError) as error:
            return self.respond(400, {"error": str(error)})
        self.respond(200, result)

    def log_message(self, *_):
        # Browser input and request bodies are never written to disk.
        pass


def main():
    parser = argparse.ArgumentParser(description="Nelloz Neural Trainingsstudio")
    parser.add_argument("--port", type=int, help="Lokaler Port; ohne Einstellung automatisch")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--local-config", type=Path, help="Lokale Studiokonfiguration als JSON")
    parser.add_argument("--active-demo", action="store_true", help="Fünf-Klassen-Demo beim Start aktivieren")
    parser.add_argument("--semg-dir", type=Path, help="Lokaler Ordner mit Nelloz-Bandaufnahmen")
    parser.add_argument("--band-launcher", type=Path, help="Vorkonfigurierter lokaler Windows-Bandrecorder")
    parser.add_argument("--training-data", type=Path, help="Lokaler Ordner für Sitzungen und aktives Modell")
    parser.add_argument("--fastpath-launcher", type=Path, help="Lokaler Starter für die gemeinsame Faust- und Schriftaufnahme")
    args = parser.parse_args()
    legacy_ports = []
    if args.local_config:
        try:
            config = model.obj(json.loads(args.local_config.read_text(encoding="utf-8")))
            if args.port is None and "port" in config:
                args.port = model.integer(config["port"], 1024, 65535, "Ungültiger lokaler Studio-Port.")
            if "legacy_port" in config:
                legacy_ports.append(config["legacy_port"])
            if "legacy_ports" in config:
                model.require(isinstance(config["legacy_ports"], list), "Ungültige frühere Studio-Ports.")
                legacy_ports.extend(config["legacy_ports"])
            legacy_ports = [model.integer(port, 1024, 65535, "Ungültiger früherer Studio-Port.")
                            for port in legacy_ports]
            model.require(args.port not in legacy_ports, "Die alte und die aktuelle Studio-Adresse müssen verschieden sein.")
            for name in ("semg_dir", "training_data", "band_launcher", "fastpath_launcher"):
                if getattr(args, name) is None and name in config:
                    setattr(args, name, (args.local_config.parent / config[name]).resolve())
            args.active_demo = args.active_demo or config.get("active_demo") is True
        except (OSError, ValueError, TypeError) as error:
            parser.error(f"Studiokonfiguration konnte nicht gelesen werden: {error}")
    if (args.band_launcher or args.fastpath_launcher) and not args.semg_dir:
        parser.error("Die Bandaufnahme benötigt --semg-dir.")
    start_page = "/?modus=beat" if args.local_config and (args.band_launcher or args.fastpath_launcher) else "/"
    if args.local_config and args.fastpath_launcher:
        start_page = "/?modus=gesten"
    try:
        with StudioHTTPServer(("127.0.0.1", args.port or 0), Handler) as server:
            if args.fastpath_launcher:
                directory = args.semg_dir / "studio-bluez"
                server.recorder = BluezRecorder(args.fastpath_launcher.resolve(strict=True), directory)
                server.capture = BandCapture(directory)
            else:
                server.recorder = BandRecorder(args.band_launcher, args.semg_dir) if args.band_launcher else None
                server.capture = BandCapture(args.semg_dir) if args.semg_dir else None
            server.data_dir = args.training_data
            server.state_lock = Lock()
            server.disk_stamp = None
            server.beat = None
            server.startup = {"live_capture": server.capture is not None,
                              "band_launcher": isinstance(server.recorder, BandRecorder),
                              "fastpath_capture": isinstance(server.recorder, BluezRecorder)}
            if server.data_dir:
                server.data_dir.mkdir(parents=True, exist_ok=True)
                sync_saved_data(server)
                if server.capture:
                    server.beat = BeatTraining(server.data_dir / "beat", server.capture, save_json)
            if args.active_demo and not server.capture and "model" not in server.startup:
                server.startup.update(demo())
            address = f"http://127.0.0.1:{server.server_port}"
            print(address, flush=True)
            print("Studio läuft. Fenster offen lassen. Strg+C beendet den lokalen Server.", flush=True)
            if not args.no_browser:
                webbrowser.open(address + start_page)
            try:
                with ExitStack() as aliases:
                    for port in dict.fromkeys(legacy_ports):
                        aliases.enter_context(legacy_address(port, address + start_page))
                    server.serve_forever()
            finally:
                if server.recorder:
                    server.recorder.stop()
    except OSError as error:
        busy = error.errno == errno.EADDRINUSE or getattr(error, "winerror", None) in (10013, 10048)
        if busy and args.port and not args.no_browser:
            address = f"http://127.0.0.1:{args.port}"
            try:
                with urlopen(address + "/api/beat-status", timeout=3) as existing:
                    same_studio = json.load(existing).get("available") is True
            except (OSError, ValueError, AttributeError):
                same_studio = False
            if same_studio:
                webbrowser.open(address + start_page)
                return
        parser.exit(2, f"Studio konnte nicht starten: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
