"""Nelloz Neural Language command-line entry point."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

from .band import Band, BandError
from .calibration import PointerCalibration, calibrate, calibrate_pointer, load_pointer_profile, load_profile
from .controls import PRESS, RELEASE, Bilingual, Contacts, Handwriting, Pointer, angle_delta, vertical_scroll_swipe
from .fist import ClipboardGestures, calibrate_fist, load_fist_profile
from .game_actions import load_game_bindings
from .input_modes import InputModes
from .lfm import LocalLFM, MODEL_DIR, WordOutput
from .scroll_profile import ScrollCalibration, ScrollGrip, load_scroll_profile


def doctor(band, args):
    print("Bandtest läuft. Bei Bedarf die Bandtaste kurz drücken. Windows-Eingabe bleibt aus.", flush=True)
    band.start(handwriting=args.writing, emg=args.emg, seconds=args.seconds, probe=args.writing,
               direct=args.direct)
    messages = Counter()
    class DryMouse:
        def move(self, dx, dy):
            actions["Zeiger"] += 1
        def click(self, side):
            actions["Rechtsklick" if side == "right" else "Linksklick"] += 1
        def button(self, side, down):
            actions["Ziehen gestartet" if down else "Ziehen beendet"] += 1
        def scroll(self, steps):
            actions["Scrollen"] += abs(steps)
        def enter(self):
            actions["Enter"] += 1
    actions = Counter()
    dry_mouse = DryMouse()
    contacts = Contacts(dry_mouse, Pointer(dry_mouse))
    while True:
        try:
            sample = band.receive(0.1)
        except EOFError:
            break
        if sample:
            now, event = sample
            kind = event["type"]
            messages[kind] += 1
            contacts.tick(now)
            if kind in ("orientation", "gyro"):
                contacts.motion(event, now)
            elif kind == "gesture":
                contacts.gesture(event, now)
            if kind == "error":
                raise BandError(event["message"])
            if kind == "notice":
                print(event["message"])
            if kind == "connected":
                print("Band authentifiziert. Warte auf die Sensordaten.", flush=True)
            if kind == "orientation" and messages[kind] == 1:
                print("Live-Ausrichtung empfangen.", flush=True)
            if kind == "writing_ready":
                print("Live-Ausgabe des Meta-Handschriftmodells empfangen.", flush=True)
            if kind == "hand":
                print("Vom Band gemeldete Seite:", event["hand"])
    print("Ausrichtung:", messages["orientation"], "Gyro:", messages["gyro"],
          "Gesten:", messages["gesture"], "EMG-Blöcke:", messages["emg"],
          "Meta-Handschrift-Blöcke:", messages["scores"])
    if actions:
        print("Erkannte Mausaktionen:", ", ".join(f"{name} {count}" for name, count in actions.items()))
    if not messages["connected"] or not messages["orientation"]:
        raise BandError("Kein Live-Ausrichtungsstrom empfangen.")
    if args.writing and not messages["scores"]:
        raise BandError("Das Band hat keine Ausgabe des Handschriftmodells geliefert.")
    if args.emg and not messages["emg"]:
        raise BandError("Das Band hat keine Live-EMG-Daten geliefert.")


def run(band, args):
    model = None if args.mouse_only else LocalLFM(args.lfm_dir)
    try:
        run_desktop(band, args, model)
    finally:
        if model:
            model.close()


MOUSE_ACTION_START = PRESS | {"tap", "singleTap", "click", "buttonHold"}
POSE_CONFIRM = RELEASE | {"tap", "singleTap"}


def starts_mouse_action(event):
    return (event.get("finger") in ("index", "middle") and not event.get("synthetic")
            and bool(MOUSE_ACTION_START.intersection((event.get("action"), event.get("derived")))))


def run_desktop(band, args, model):
    if sys.platform != "win32":
        raise RuntimeError("Die Maus- und Texteingabe benötigt Windows.")
    from .windows import Desktop, KeySpeech
    import msvcrt
    writing = not args.mouse_only
    fist_path = args.fist_profile
    scroll_path = getattr(args, "scroll_profile", None)
    scroll_profile = None
    try:
        game_bindings = load_game_bindings(getattr(args, "game_bindings", None))
    except (ValueError, OSError) as exc:
        print(f"Nelloz: Spielbelegung konnte nicht geladen werden. {exc}", flush=True)
        game_bindings = load_game_bindings(None)
    if scroll_path:
        try:
            scroll_profile = load_scroll_profile(scroll_path)
        except (ValueError, OSError) as exc:
            print(f"Nelloz: Mausradprofil konnte nicht geladen werden. {exc}", flush=True)
    stop_requested = getattr(args, "stop_requested", None)
    scroll_trace = getattr(args, "scroll_trace", None)
    frequency = None
    if writing:
        try:
            from wordfreq import zipf_frequency
        except ImportError as exc:
            raise RuntimeError("Zuerst nelloz.cmd setup für die Handschrift ausführen.") from exc
        frequency = zipf_frequency
    palm = load_profile(args.profile) if args.profile else ()
    profile_path = getattr(args, "pointer_profile", None)
    pointer_profile = load_pointer_profile(profile_path)
    print("Nelloz Neural Language verbindet das Band. Bei Bedarf die Bandtaste kurz drücken.",
          flush=True)
    band.start(handwriting=writing, emg=fist_path is not None or scroll_path is not None, direct=args.direct)
    with Desktop(writing=writing, size=args.cursor_size, clipboard=fist_path is not None) as desktop:
        motion_filter = None
        if getattr(args, "experimental_motion", False):
            from .context.neural import ExperimentalMotion
            motion_filter = ExperimentalMotion()
        pointer = Pointer(desktop, args.gain or desktop.default_gain(), invert_y=args.invert_y,
                          profile=pointer_profile, motion_filter=motion_filter)
        contacts = Contacts(desktop, pointer, *palm, learned_scroll=scroll_profile is not None)
        scroll_grip = ScrollGrip(scroll_profile) if scroll_profile else None
        word_output = WordOutput(desktop) if writing else None
        writer = Handwriting(desktop, Bilingual(frequency), args.word_pause, word_output)
        clipboard = ClipboardGestures(desktop, load_fist_profile(fist_path)) if fist_path and fist_path.is_file() else None
        speech = KeySpeech()
        speak_keys = sys.stdin is None or getattr(args, "speak_keys", False)
        def announce(label):
            print(label, flush=True)

        def announce_key(label):
            if sys.stdin is not None:
                announce(label)
            if speak_keys:
                speech.say(label)

        def announce_calibration(label):
            announce(label)
            speech.say(label)

        def apply_pointer_profile(profile):
            pointer.profile = profile
            contacts.clear()

        def apply_scroll_profile(profile):
            nonlocal scroll_grip
            contacts.clear()
            contacts.learned_scroll = True
            scroll_grip = ScrollGrip(profile)

        pointer_calibration = (PointerCalibration(profile_path, announce_calibration, apply_pointer_profile)
                               if profile_path else None)
        scroll_calibration = (ScrollCalibration(scroll_path, announce_calibration, apply_scroll_profile)
                              if scroll_path else None)
        calibrations = {"calibrate": pointer_calibration, "learn-scroll": scroll_calibration}
        calibration = None
        modes = InputModes(desktop, contacts, announce, announce_key, game_gain=getattr(args, "game_gain", 12),
                           game_bindings=game_bindings)

        def clear_writing():
            writer.clear()
            if word_output:
                word_output.clear()
            if clipboard:
                clipboard.clear()
            if scroll_grip:
                scroll_grip.clear()

        enabled = not getattr(args, "start_paused", False)
        connected = False
        live_orientation = False
        live_emg = False
        last_orientation = None
        was_writing = False
        model_requested = False
        lfm_status_shown = False
        start = time.monotonic()
        trace_until = 0.0
        trace_next = 0.0
        trace_origin = None
        context_runtime = None
        motion_trace = None
        if getattr(args, "motion_trace", None):
            try:
                from .context.motion_trace import MotionTrace
                motion_trace = MotionTrace(args.motion_trace)
                print("Zeigeraufnahme: B wechselt zwischen Ruhe, Bewegung und Aus.", flush=True)
            except OSError as error:
                print(f"Zeigeraufnahme nicht geöffnet ({error}).", flush=True)
        context_mode = getattr(args, "context", "off")
        if context_mode != "off":
            try:
                from .context.runtime import ContextRuntime
                context_runtime = ContextRuntime(getattr(args, "context_model", None), mode=context_mode,
                                                 learning_path=getattr(args, "learn_context", None),
                                                 inspector=getattr(args, "context_inspector", None))
                desktop.on_context_action = context_runtime.observe_action
                print("Kontextmodell: " + ("aktiviert" if context_runtime.qualified else "Beobachtungsmodus"),
                      flush=True)
            except (OSError, RuntimeError, ValueError, ImportError) as error:
                print(f"Kontextmodell nicht geladen ({error}). Normale Steuerung aktiv.", flush=True)
        try:
            while True:
                if stop_requested and stop_requested():
                    return
                now = time.monotonic()
                if last_orientation is not None and now - last_orientation > 4:
                    raise BandError("Das Band liefert keine Ausrichtungsdaten mehr.")
                hotkey = desktop.hotkey()
                if hotkey == "pause":
                    if calibration:
                        calibration.cancel()
                    enabled = not enabled
                    args.start_paused = not enabled
                    modes.switch("desktop", now)
                    clear_writing()
                    print("Aktiv." if enabled else "Pausiert. Alt+S setzt fort.", flush=True)
                elif hotkey in calibrations and enabled and live_orientation and calibrations[hotkey]:
                    selected = calibrations[hotkey]
                    if calibration is selected and calibration.active:
                        calibration.capture(now)
                    else:
                        if calibration:
                            calibration.cancel()
                        modes.switch("desktop", now)
                        clear_writing()
                        calibration = selected
                        calibration.start(now)
                elif hotkey and enabled and connected:
                    if hotkey in ("keyboard", "game"):
                        if calibration:
                            calibration.cancel()
                        modes.switch(hotkey, now)
                        clear_writing()
                if calibration:
                    calibration.tick(now)
                calibrating = bool(calibration and calibration.active)
                modes.tick(now)
                if context_runtime:
                    context_runtime.set_allowed(enabled and connected and live_orientation and not calibrating
                                                and modes.mode == "desktop" and not writer.writing)
                if scroll_grip and modes.mode == "desktop" and not calibrating:
                    contacts.set_scroll_grip(scroll_grip.tick(now), now)
                desktop.cursor(enabled and live_orientation and modes.mode == "desktop" and not calibrating)
                if (connected and not calibrating and modes.mode == "desktop"
                        and sys.stdin is not None and sys.stdin.isatty() and msvcrt.kbhit()):
                    key = msvcrt.getwch().lower()
                    if context_runtime and key in ("j", "x"):
                        context_runtime.explicit_feedback(reject=key == "x")
                    if motion_trace and key == "b":
                        phase = motion_trace.next_phase()
                        print(f"Zeigeraufnahme: {phase or 'aus'}.", flush=True)
                    if key == "y":
                        contacts.clear()
                        pointer.invert_y = not pointer.invert_y
                        print("Y-Achse invertiert." if pointer.invert_y else "Y-Achse normal.", flush=True)
                    if key in ("+", "-"):
                        change = 4 if key == "+" else -4
                        contacts.pointer.gain = max(6, min(80, contacts.pointer.gain + change))
                        print(f"Zeigerempfindlichkeit: {contacts.pointer.gain:g} Pixel pro Grad.", flush=True)
                    if key == "k" and fist_path:
                        if context_runtime:
                            context_runtime.set_allowed(False)
                        contacts.clear()
                        clear_writing()
                        band.send("writing-off")
                        model_requested = False
                        try:
                            calibrate_fist(band, fist_path)
                            clipboard = ClipboardGestures(desktop, load_fist_profile(fist_path))
                            print("Faust und offene Hand sind jetzt aktiv.", flush=True)
                        except RuntimeError as exc:
                            print(f"Nelloz: {exc}", flush=True)
                        finally:
                            last_orientation = time.monotonic()
                    if key == "v" and profile_path:
                        if context_runtime:
                            context_runtime.set_allowed(False)
                        contacts.clear()
                        clear_writing()
                        band.send("writing-off")
                        model_requested = False
                        try:
                            pointer.profile = calibrate_pointer(band, profile_path)
                            pointer.reset()
                        except (RuntimeError, ValueError, OSError) as exc:
                            print(f"Nelloz: {exc}", flush=True)
                        finally:
                            last_orientation = time.monotonic()
                focus = (desktop.focus() if writing and enabled and modes.mode == "desktop"
                         and not calibrating else None)
                want_model = focus is not None
                if connected and model_requested != want_model:
                    band.send("writing-on" if want_model else "writing-off")
                    model_requested = want_model
                writer.tick(now, focus)
                if word_output:
                    word_output.tick(focus)
                    if not lfm_status_shown and word_output.startup and word_output.startup.done():
                        lfm_status_shown = True
                        print("LFM3-1.7B ist lokal bereit." if word_output.startup.result()
                              else "LFM3 startet nicht. Wörterbuchkorrektur aktiv.", flush=True)
                contacts.tick(now)
                try:
                    item = band.receive()
                except EOFError:
                    if not connected and band.stderr:
                        raise BandError(band.stderr[-1])
                    raise BandError("Die Bandverbindung wurde beendet.")
                if not item:
                    if not connected and now - start > 108:
                        raise BandError("Das Band wurde nicht rechtzeitig verbunden.")
                    continue
                received, event = item
                kind = event["type"]
                if kind == "error":
                    raise BandError(event["message"])
                if kind == "notice":
                    print(event["message"], flush=True)
                if kind == "connected":
                    connected = True
                    last_orientation = received
                    print("Band authentifiziert. Warte auf Live-Daten.", flush=True)
                    print(f"Zeiger: {contacts.pointer.gain:g} Pixel pro Grad. Im Terminal mit + und − nachstellen.",
                          flush=True)
                    print(f"Y-Achse {'invertiert' if pointer.invert_y else 'normal'}. "
                          "Im Terminal mit Y umschalten.", flush=True)
                    if fist_path and clipboard is None:
                        print("Für Faust-Kopieren und Öffnen-Einfügen im Nelloz-Terminal K drücken.", flush=True)
                    if profile_path:
                        print("V kalibriert die Zeigerachsen im laufenden Terminal.", flush=True)
                    if scroll_path and not scroll_grip:
                        print("Strg+Alt+R kalibriert den Drei-Finger-Griff fürs Mausrad.", flush=True)
                if kind == "orientation" and connected:
                    last_orientation = received
                    if not live_orientation:
                        live_orientation = True
                        print("Band verbunden, Ausrichtung live. Alt+S pausiert. Strg+Alt+K Tastatur, Strg+Alt+G Spiel.",
                              flush=True)
                        if word_output and model:
                            try:
                                if model.start():
                                    word_output.use_model(model)
                                    print("Lade die lokale LFM3-1.7B-Handschriftkorrektur.", flush=True)
                                else:
                                    print("LFM3-Dateien fehlen. Wörterbuchkorrektur aktiv.", flush=True)
                            except OSError as exc:
                                print(f"LFM3 startet nicht. Wörterbuchkorrektur aktiv. {exc}", flush=True)
                if kind == "writing_ready":
                    print("Meta-Handschriftmodell liefert Daten.", flush=True)
                if kind == "emg" and not live_emg:
                    live_emg = True
                    print("Muskelsignale des Bands live.", flush=True)
                if kind == "gesture" and modes.game_release(event):
                    continue
                if not enabled or not connected or now - received > 0.18:
                    continue
                if (context_runtime and getattr(args, "context_test_scroll", False)
                        and kind == "gesture" and modes.mode == "desktop" and not calibrating
                        and context_runtime.test_scroll(vertical_scroll_swipe(event), received)):
                    continue
                if context_runtime:
                    context_runtime.feed(event, received)
                if motion_trace and modes.mode == "desktop":
                    motion_trace.feed(event)
                if calibrating:
                    if calibration is pointer_calibration:
                        if (kind == "gesture" and event.get("finger") == "middle" and not event.get("synthetic")
                                and POSE_CONFIRM.intersection((event.get("action"), event.get("derived")))):
                            calibration.capture(received)
                        elif kind == "orientation":
                            calibration.motion(event, received)
                    elif kind == "emg":
                        calibration.feed(event, received)
                    continue
                if (kind == "scores" and focus is not None and
                        (writer.writing or contacts.pressed_at is None and received - contacts.last_edge > .19)):
                    writer.push(event["scores"], received, focus)
                if writer.writing and not was_writing:
                    if context_runtime:
                        context_runtime.set_allowed(False)
                    contacts.clear()
                    if clipboard:
                        clipboard.reset_detection()
                was_writing = writer.writing
                if kind == "gesture":
                    mouse_action = starts_mouse_action(event) or (
                        modes.mode == "desktop" and vertical_scroll_swipe(event) != 0)
                    target_mode = modes.gesture_mode(event, received)
                    if target_mode:
                        modes.switch(target_mode, received)
                        if context_runtime:
                            context_runtime.set_allowed(False)
                        clear_writing()
                    elif writer.writing and not mouse_action:
                        continue
                    else:
                        if mouse_action and (writer.writing or word_output and word_output.pending):
                            writer.clear()
                            if word_output:
                                word_output.clear(focus)
                            was_writing = False
                        trace_gesture = (scroll_trace and modes.mode == "desktop"
                                         and event.get("finger") in ("index", "middle")
                                         and scroll_trace.is_file())
                        if trace_gesture and received >= trace_until:
                            trace_origin = contacts.last_angles
                            trace_next = received + .08
                        modes.gesture(event, received, emitted_at=time.monotonic())
                        if trace_gesture:
                            trace_until = received + .65
                            announce(f"Scrollprobe {received - start:.3f} {event.get('finger')} "
                                     f"{event.get('action')}/{event.get('derived')} "
                                     f"synthetisch={bool(event.get('synthetic'))} "
                                     f"Zeigefinger={contacts.pressed_at is not None} "
                                     f"Mittelfinger={contacts.middle_pressed} "
                                     f"Handfläche_oben={contacts.roll_up} "
                                     f"Scrollprüfung={contacts.scroll_candidate is not None}")
                elif kind in ("orientation", "gyro"):
                    if writer.writing:
                        contacts.motion(event, received, track_only=True)
                        continue
                    was_scrolling = contacts.scroll_started is not None
                    modes.motion(event, received)
                    if (kind == "orientation" and trace_origin and contacts.last_angles
                            and trace_next <= received < trace_until and scroll_trace.is_file()):
                        x, y = contacts.last_angles[:2]
                        announce(f"Scrollprobe {received - start:.3f} "
                                 f"seitlich={angle_delta(x, trace_origin[0]):+.1f}° "
                                 f"vertikal={y - trace_origin[1]:+.1f}°")
                        trace_next = received + .12
                    if not was_scrolling and contacts.scroll_started is not None:
                        print("Scrollen aktiv.", flush=True)
                elif kind == "emg" and modes.mode == "desktop" and not writer.writing:
                    if scroll_grip:
                        contacts.set_scroll_grip(scroll_grip.feed(event, received), received)
                    if clipboard:
                        if contacts.pressed_at is not None or received - contacts.last_edge < .18:
                            clipboard.reset_detection()
                        else:
                            action = clipboard.feed(event, received)
                            if action:
                                print("Auswahl kopiert." if action == "copied" else "Eingefügt.", flush=True)
        finally:
            if context_runtime:
                context_runtime.close()
            if motion_trace:
                motion_trace.close()
                if motion_trace.lost or motion_trace.error:
                    print(f"Zeigeraufnahme: {motion_trace.lost} verlorene Werte. {motion_trace.error or ''}", flush=True)
            if calibration:
                calibration.cancel()
            modes.switch("desktop", time.monotonic())
            speech.close()
            if word_output:
                word_output.close()
            if clipboard:
                clipboard.clear()
            contacts.clear()


def model_check(path):
    model = LocalLFM(path)
    try:
        if not model.start() or not model.wait_ready():
            raise RuntimeError("LFM3 ist nicht bereit. Zuerst nelloz.cmd setup-lfm ausführen.")
        cases = [
            (("doq", "dog", "dot"), ("I", "walk", "my", "pet"), 1),
            (("Waser", "Wasser"), ("Ich", "trinke", "ein", "Glas"), 1),
            (("isabel", "isabal", "Isabel"), ("Meine", "Tochter", "heißt"), 2),
        ]
        for choices, context, expected in cases:
            start = time.monotonic()
            selected = model.choose(choices, context)
            print(f"{choices[0]} → {choices[selected]} ({time.monotonic()-start:.2f} s)", flush=True)
            if selected != expected:
                raise RuntimeError("LFM3 konnte ein Testwort nicht im Kontext korrigieren.")
    finally:
        model.close()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="nelloz", description="Nelloz Neural Language für Windows.")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("lfm-check", help="Lokales LFM3-Modell mit Testwörtern prüfen").add_argument(
        "--lfm-dir", type=Path, default=MODEL_DIR)
    for name in ("run", "doctor", "calibrate", "calibrate-fist", "calibrate-pointer"):
        current = sub.add_parser(name, help={
            "run": "Maus und Handschrift einschalten",
            "doctor": "Live-Signale prüfen, ohne Windows-Eingabe",
            "calibrate": "Normale und umgedrehte Handfläche kalibrieren",
            "calibrate-fist": "Faust und offene Hand für die Zwischenablage kalibrieren",
            "calibrate-pointer": "Horizontale und vertikale Zeigerachsen kalibrieren",
        }[name])
        current.add_argument("--distro", default="NeuralBandLab", help="Name der WSL-2-Distribution")
        current.add_argument("--user", default="bandlab", help="WSL-Benutzer der gespeicherten Bandkopplung")
        current.add_argument("--usb", help="VID:PID des USB-Bluetooth-Adapters für usbipd")
        current.add_argument("--firmware", type=Path, help="Ordner mit den DDC/SFI-Dateien des Intel-Adapters")
        current.add_argument("--address", help="Bluetooth-Adresse bei mehreren lokal gekoppelten Bändern")
        current.add_argument("--name", help="Genauer Name für die Auswahl bei privater Bluetooth-Adresse")
        current.add_argument("--direct", action="store_true", help="Direkten L2CAP-Verbindungsweg versuchen")
    probe = sub.choices["doctor"]
    probe.add_argument("--writing", action="store_true", help="Kanal des Meta-Handschriftmodells zusätzlich prüfen")
    probe.add_argument("--emg", action="store_true", help="Roh-EMG zusätzlich prüfen")
    probe.add_argument("--seconds", type=int, default=14, choices=range(3, 61), metavar="3–60")
    running = sub.choices["run"]
    running.add_argument("--mouse-only", action="store_true")
    running.add_argument("--lfm-dir", type=Path, default=MODEL_DIR, help="Ordner mit lokalem LFM3-Modell")
    running.add_argument("--gain", type=float, help="Zeigerpixel pro Grad. Standard richtet sich nach Bildschirmbreite")
    running.add_argument("--invert-y", action="store_true", help="Vertikale Zeigerbewegung umkehren")
    running.add_argument("--cursor-size", type=int, default=48, choices=range(28, 97), metavar="28–96")
    running.add_argument("--word-pause", type=float, default=.52, help="Wortende nach so vielen Sekunden")
    running.add_argument("--profile", type=Path, help="Mit calibrate gespeichertes Handflächenprofil")
    running.add_argument("--fist-profile", type=Path, help="Faustprofil laden oder im laufenden Terminal mit K kalibrieren")
    running.add_argument("--pointer-profile", type=Path, default=Path("zeigerprofil.json"),
                         help="Zeigerprofil laden oder im laufenden Terminal mit V kalibrieren")
    running.add_argument("--scroll-profile", type=Path, default=Path("scrollprofil.json"),
                         help="Mausradprofil laden oder mit Strg+Alt+R kalibrieren")
    running.add_argument("--game-gain", type=float, default=12, help="Relative Mausbewegung je Grad im Spielmodus")
    running.add_argument("--game-bindings", type=Path, default=Path("spielbelegung.json"),
                         help="JSON-Datei für die Tasten der vier Daumenwische")
    running.add_argument("--speak-keys", action="store_true", help="Ausgewählte Tastaturtasten laut vorlesen")
    running.add_argument("--context", choices=("off", "shadow", "active"), default="off",
                         help="Kontextmodell optional starten. Aktive Eingabe erfordert ein qualifiziertes Modell.")
    running.add_argument("--context-model", type=Path, help="Lokales JSON-Modell für Nelloz Neural 2.0")
    running.add_argument("--learn-context", type=Path, help="Explizit lokale Gestenaufzeichnung in dieser SQLite-Datei erlauben")
    running.add_argument("--context-inspector", type=Path, help="Letzte Vorhersage als bereinigtes JSON ausgeben")
    running.add_argument("--experimental-motion", action="store_true", help="Separaten adaptiven Bewegungsfilter einschalten")
    running.add_argument("--motion-trace", type=Path, help="Freiwillige Ruhe- und Bewegungsaufnahme mit B")
    sub.choices["calibrate"].add_argument("--profile", type=Path, default=Path("bandprofil.json"))
    sub.choices["calibrate-fist"].add_argument("--profile", type=Path, default=Path("faustprofil.json"))
    sub.choices["calibrate-pointer"].add_argument("--profile", type=Path, default=Path("zeigerprofil.json"))
    args = parser.parse_args(argv)
    if args.action == "run" and not ((args.gain is None or 1 <= args.gain <= 80)
                                      and 1 <= args.game_gain <= 80 and 0.35 <= args.word_pause <= 3):
        parser.error("--gain und --game-gain müssen 1 bis 80, --word-pause 0.35 bis 3 sein.")
    try:
        if args.action == "lfm-check":
            model_check(args.lfm_dir)
            return 0
        with Band(args.distro, args.user, args.usb, args.firmware, args.name, args.address) as band:
            if args.action == "doctor":
                doctor(band, args)
            elif args.action == "calibrate":
                band.start(direct=args.direct)
                calibrate(band, args.profile)
            elif args.action == "calibrate-fist":
                band.start(emg=True, direct=args.direct)
                calibrate_fist(band, args.profile)
            elif args.action == "calibrate-pointer":
                band.start(direct=args.direct)
                calibrate_pointer(band, args.profile)
            else:
                run(band, args)
    except KeyboardInterrupt:
        print("\nNelloz wurde beendet.")
    except (RuntimeError, ValueError, OSError, EOFError) as exc:
        print(f"Nelloz: {exc or 'Die Bandverbindung wurde beendet.'}", file=sys.stderr)
        return 1
    return 0
