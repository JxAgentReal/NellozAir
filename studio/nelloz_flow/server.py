"""Loopback studio and a small, separately authenticated phone surface."""

import argparse
import errno
from http.server import BaseHTTPRequestHandler
from io import BytesIO
import ipaddress
import json
from pathlib import Path
import re
import socket
import sys
from threading import Thread
from urllib.parse import urlsplit
from urllib.request import urlopen
import webbrowser

from studio import StudioHTTPServer
from . import pocket_one_finger, prompts, signal
from .morse import LETTERS, MORSE, describe_task, fast_alphabet
from .pocket import lesson
from .pocket_clocked import phrase_entries
from .pocket_code import COMMANDS, LITERAL, book, sprint_book, sprint_letters
from .pocket_rhythm import PHRASE_REPETITIONS
from .service import AIR_MODES, LOCAL_OWNER, PHONE_MODES, Flow, SharedBand, ident


ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).with_name("web")
DESK_ASSETS = {
    "/": ("morse.html", "text/html"),
    "/morse": ("morse.html", "text/html"),
    "/morse.js": ("morse.js", "text/javascript"),
    "/pocket": ("pocket.html", "text/html"),
    "/pocket.js": ("pocket.js", "text/javascript"),
    "/pocket.css": ("pocket.css", "text/css"),
    "/flow": ("desk.html", "text/html"),
    "/desk.js": ("desk.js", "text/javascript"),
    "/shared.js": ("shared.js", "text/javascript"),
    "/flow.css": ("flow.css", "text/css"),
}
PHONE_ASSETS = {
    "/": ("morse.html", "text/html"),
    "/morse": ("morse.html", "text/html"),
    "/morse.js": ("morse.js", "text/javascript"),
    "/flow": ("phone.html", "text/html"),
    "/phone.js": ("phone.js", "text/javascript"),
    "/shared.js": ("shared.js", "text/javascript"),
    "/flow.css": ("flow.css", "text/css"),
}
TOKEN = re.compile("[a-zA-Z0-9_-]{43}")


def outgoing_ipv4():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        # A UDP connect only selects a local route. It sends no datagram.
        probe.connect(("192.0.2.1", 9))
        chosen = ipaddress.IPv4Address(probe.getsockname()[0])
        if chosen.is_private and not chosen.is_loopback and not chosen.is_link_local:
            return str(chosen)
    raise OSError("Keine IPv4-Adresse für das lokale WLAN gefunden.")


def text_arg(value, maximum=1000):
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError("Der Text ist zu lang.")
    return value


class FlowHandler(BaseHTTPRequestHandler):
    @property
    def flow(self):
        return self.server.flow

    def write_body(self, status, body=b"", content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def reply(self, status, record):
        self.write_body(status, json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8"))

    def host_ok(self):
        if self.headers.get("Host") != self.server.origin.removeprefix("http://"):
            return False
        if self.server.phone:
            return ipaddress.IPv4Address(self.client_address[0]) in self.server.network
        return self.client_address[0] == "127.0.0.1"

    def phone_owner(self, touch=False):
        from_header = self.headers.get("Authorization", "").removeprefix("Bearer ")
        return self.flow.store.phone_owner(from_header, touch) if TOKEN.fullmatch(from_header) else None

    def pair_details(self, rotate=False):
        origin = self.server.phone_origin
        if origin is None:
            return {"url": None, "issue": self.server.phone_issue}
        key, expires = self.flow.pairing.invitation(rotate)
        return {"url": origin + "/#" + key, "expires_ms": round(expires * 1000), "qr": self.server.qr is not None}

    def qr(self):
        info = self.pair_details()
        if not info.get("qr"):
            return self.reply(404, {"error": "Der kopierbare Handy-Link ist am PC verfügbar."})
        png = self.server.qr.make(info["url"])
        stream = BytesIO()
        png.save(stream, format="PNG")
        self.write_body(200, stream.getvalue(), "image/png")

    def do_GET(self):
        if not self.host_ok():
            return self.reply(403, {"error": "Öffne Neural Flow über die angezeigte Adresse."})
        route = urlsplit(self.path).path
        if route == "/favicon.ico":
            return self.write_body(204)
        assets = PHONE_ASSETS if self.server.phone else DESK_ASSETS
        if route in assets:
            file, mime = assets[route]
            return self.write_body(200, (WEB / file).read_bytes(), mime)
        try:
            if self.server.phone and route == "/api/status":
                if not self.phone_owner(touch=True):
                    return self.reply(403, {"error": "Verbinde dieses Handy über den QR-Code am PC."})
                return self.reply(200, {"band": self.flow.band.status()})
            if not self.server.phone:
                if route == "/api/identity":
                    return self.reply(200, {"app": "nelloz-neural-flow"})
                if route == "/pair.png":
                    return self.qr()
                if route == "/api/invitation":
                    return self.reply(200, self.pair_details())
                if route == "/api/status":
                    return self.reply(200, {"band": self.flow.band.status(), "phones": self.flow.store.active_phones(),
                                           "samples": self.flow.store.summary(), "anchor_samples": self.flow.store.summary(anchor_only=True),
                                           "training": self.flow.model.health(),
                                           "phone_ready": self.server.phone_origin is not None})
        except (OSError, ValueError) as error:
            return self.reply(400, {"error": str(error)})
        self.reply(404, {"error": "Seite nicht gefunden."})

    def do_POST(self):
        received = signal.unix_ms()
        if not self.host_ok() or self.headers.get("Origin") != self.server.origin:
            return self.reply(403, {"error": "Nur Aufrufe aus dem lokalen Neural-Flow-Fenster sind erlaubt."})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "JSON erforderlich."})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 64000:
                raise ValueError("Diese Anfrage enthält zu viele Daten.")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("JSON-Objekt erwartet.")
            route = urlsplit(self.path).path
            owner = LOCAL_OWNER
            if self.server.phone:
                if route == "/api/pair":
                    return self.reply(200, {"token": self.flow.pairing.claim(payload.get("key"))})
                owner = self.phone_owner(touch=True)
                if not owner:
                    return self.reply(403, {"error": "Die Handy-Verbindung ist abgelaufen. Scanne den Code erneut."})
            answer = self.action(route, payload, owner, received)
        except (OSError, ValueError, UnicodeError) as error:
            return self.reply(400, {"error": str(error)})
        except LookupError:
            return self.reply(404, {"error": "Aktion nicht verfügbar."})
        self.reply(200, answer)

    def action(self, route, payload, owner, received):
        if route == "/api/clock":
            return {"received": received, "sent": signal.unix_ms()}
        if route == "/api/session":
            modes = PHONE_MODES if self.server.phone else AIR_MODES
            if payload.get("mode") not in modes:
                raise ValueError("Trainingsmodus auswählen.")
            return self.flow.store.new_session(owner, payload["mode"], payload.get("role"))
        if route == "/api/record":
            return self.flow.record(payload, owner)
        if route == "/api/suggest":
            return self.flow.suggest(text_arg(payload.get("text")))
        if route == "/api/remember":
            self.flow.remember(text_arg(payload.get("text")))
            return {"saved": True}
        if route == "/api/band":
            return self.flow.band.start()
        if route.startswith("/api/pocket-"):
            if self.server.phone:
                raise LookupError("Pocket ist am PC verfügbar.")
            if route == "/api/pocket-status":
                return self.flow.pocket.health()
            if route == "/api/pocket-book":
                sprint = payload.get("book") == "sprint"
                codes = sprint_book(payload.get("language")) if sprint else book(payload.get("language"))
                entries = sorted(codes, key=lambda word: (len(codes[word]), len(word), word))
                return {"commands": {name: codes[name] for name in COMMANDS if name in codes},
                        "letters": sprint_letters() if sprint else LITERAL,
                        "entries": [{"text": word, "code": codes[word]} for word in entries if word not in COMMANDS],
                        "version": "tatoeba-prefix-v1"}
            if route == "/api/pocket-lesson":
                mode = payload.get("mode")
                if mode not in ("codes", "sentences", "open", "sprint", "sprint-open", "sprint-own"):
                    raise ValueError("Wähle eine Übung.")
                return lesson(payload.get("language"), mode, payload.get("word"))
            if route == "/api/pocket-round":
                return self.flow.pocket.new_round(payload.get("posture"), payload.get("role"), payload.get("donning"),
                                                  payload.get("short") is True)
            if route == "/api/pocket-take":
                return self.flow.pocket.collect(ident(payload.get("id")), payload.get("position"), payload.get("at"))
            if route == "/api/pocket-rhythm-start":
                return self.flow.pocket.rhythm_start(payload.get("posture"), payload.get("pattern"), payload.get("interval"))
            if route == "/api/pocket-clocked-phrases":
                if payload.get("single") is True:
                    return {"entries": pocket_one_finger.catalog(payload.get("language")), "repetitions": PHRASE_REPETITIONS,
                            "pilot": pocket_one_finger.PILOT}
                return {"entries": phrase_entries(payload.get("language")), "repetitions": PHRASE_REPETITIONS}
            if route == "/api/pocket-rhythm-finish":
                return self.flow.pocket.rhythm_finish(ident(payload.get("id")))
            if route == "/api/pocket-text-trial":
                return self.flow.pocket.text_trial(payload.get("language"), payload.get("mode"),
                                                   payload.get("source"), payload.get("posture"), payload.get("live_id"),
                                                   payload.get("long") is True)
            if route == "/api/pocket-score-text":
                return self.flow.pocket.score_text(ident(payload.get("id")), payload.get("written"), payload.get("elapsed"))
            if route == "/api/pocket-fit":
                return self.flow.pocket.fit(payload.get("short") is True)
            if route == "/api/pocket-fit-transitions":
                return self.flow.pocket.fit_transitions(payload.get("posture"))
            if route == "/api/pocket-arm":
                return self.flow.pocket.arm(payload.get("sprint") is True, payload.get("candidate") is True,
                                            payload.get("detector", "release"))
            if route == "/api/pocket-live":
                return self.flow.pocket.read(ident(payload.get("id")))
            if route == "/api/pocket-stop":
                return self.flow.pocket.stop(ident(payload.get("id")))
        if route == "/api/morse-status":
            return {"band": self.flow.band.status(), "ready": self.flow.morse.ready()}
        if route == "/api/morse-alphabet":
            scheme = payload.get("scheme")
            if scheme not in ("fast", "letters"):
                raise ValueError("Morse-Eingabeart auswählen.")
            alphabet = fast_alphabet() if scheme == "fast" else MORSE
            return {"groups": [{"label": char if char != " " else "Leerzeichen", "code": alphabet[char]}
                               for char in LETTERS + (" " if scheme == "fast" else "")]}
        if route in ("/api/morse-start", "/api/morse-task", "/api/morse-next"):
            language, scheme = payload.get("language"), payload.get("scheme")
            if language not in ("de", "en") or scheme not in ("fast", "letters"):
                raise ValueError("Sprache und Morse-Eingabeart auswählen.")
            if route == "/api/morse-start":
                learn = payload.get("learn") is True
                free = payload.get("free") is True
                verify = payload.get("verify") is True
                if sum((learn, free, verify)) > 1:
                    raise ValueError("Wähle genau einen Eingabemodus.")
                return self.flow.morse.arm(owner, scheme, learn, free, verify)
            if route == "/api/morse-task":
                material = payload.get("material")
                if material not in ("sentences", "words", "alphabet", "quick"):
                    raise ValueError("Buchstaben, Wörter oder Sätze auswählen.")
                target = self.flow.store.new_session(owner, f"morse-{language}-{material}", "train")
            else:
                target = self.flow.store.advance_morse(ident(payload.get("id")), owner,
                                                       payload.get("position"), language)
            return describe_task(target, scheme)
        if route == "/api/morse-live":
            missed = payload.get("missed")
            return self.flow.morse.poll(owner, ident(payload.get("id")), missed if type(missed) is int else None)
        if route == "/api/morse-stop":
            self.flow.morse.stop(owner, ident(payload.get("id")))
            return {"stopped": True}
        if self.server.phone:
            raise LookupError
        if route == "/api/invitation":
            return self.pair_details(rotate=True)
        if route == "/api/disconnect":
            self.flow.pairing.revoke()
            return self.pair_details()
        if route == "/api/model":
            self.flow.model.start(action=payload.get("action", "train"), force=True)
            return self.flow.model.health()
        if route == "/api/listen":
            return self.flow.listen.arm()
        if route == "/api/live":
            return self.flow.listen.poll(ident(payload.get("id")), text_arg(payload.get("context", "")))
        if route == "/api/listen-stop":
            self.flow.listen.stop(ident(payload.get("id")))
            return {"stopped": True}
        raise LookupError

    def log_message(self, *_):
        # Do not log pairing tokens, typed text or sensor traces.
        pass


def attach_phone(flow, ip, port, prefix, desk):
    bind = str(ipaddress.IPv4Address(ip))
    address = ipaddress.IPv4Address(bind)
    if not address.is_private or address.is_loopback or address.is_link_local:
        raise ValueError("Der Handy-Dienst benötigt eine IPv4-Adresse im lokalen WLAN.")
    server = StudioHTTPServer((bind, port), FlowHandler)
    server.flow = flow
    server.phone = True
    server.network = ipaddress.IPv4Network(f"{bind}/{prefix}", strict=False)
    server.origin = f"http://{bind}:{server.server_port}"
    desk.phone_origin = server.origin
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, worker


def main(argv=None):
    parser = argparse.ArgumentParser(description="Nelloz Neural Flow")
    parser.add_argument("--config", type=Path, default=ROOT / "studio.local.json")
    parser.add_argument("--port", type=int, default=53277)
    parser.add_argument("--phone-port", type=int, default=53278)
    parser.add_argument("--lan-ip")
    parser.add_argument("--lan-prefix", type=int, default=24)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    capture = (args.config.parent / config["semg_dir"]).resolve()
    training = (args.config.parent / config["training_data"]).resolve()
    flow = Flow(training / "flow", SharedBand(capture, f"http://127.0.0.1:{config.get('port', 53275)}", ROOT),
                pocket_dir=capture / "nelloz-pocket")
    dependency_dir = capture / "nelloz-flow-deps"
    if dependency_dir.is_dir():
        sys.path.insert(0, str(dependency_dir))
    try:
        import qrcode
    except ImportError:
        qrcode = None
    try:
        desk = StudioHTTPServer(("127.0.0.1", args.port), FlowHandler)
    except OSError as error:
        busy = error.errno == errno.EADDRINUSE or getattr(error, "winerror", None) in (10013, 10048)
        if busy and not args.no_browser and args.port:
            origin = f"http://127.0.0.1:{args.port}"
            try:
                with urlopen(origin + "/api/identity", timeout=2) as response:
                    same = json.load(response).get("app") == "nelloz-neural-flow"
            except (OSError, ValueError, AttributeError):
                same = False
            if same:
                webbrowser.open(origin + "/")
                return
        parser.exit(2, f"Neural Flow konnte nicht starten: {error}\n")
    with desk:
        desk.flow = flow
        desk.phone = False
        desk.origin = f"http://127.0.0.1:{desk.server_port}"
        desk.phone_origin = None
        desk.phone_issue = None
        desk.qr = qrcode
        phone = None
        try:
            phone = attach_phone(flow, args.lan_ip or outgoing_ipv4(), args.phone_port, args.lan_prefix, desk)
        except (OSError, ValueError) as error:
            desk.phone_issue = f"Handy-Dienst konnte nicht starten: {error}"
        print(desk.origin, flush=True)
        print("Handy-WLAN bereit." if phone else desk.phone_issue, flush=True)
        if not args.no_browser:
            webbrowser.open(desk.origin + "/")
        try:
            desk.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if phone:
                server, thread = phone
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    main()
