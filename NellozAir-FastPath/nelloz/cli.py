"""Nelloz Neural Language command-line entry point."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

from .band import Band, BandError
from .calibration import PointerCalibration, calibrate, calibrate_pointer, load_pointer_profile, load_profile
from .controls import PRESS, RELEASE, Bilingual, Contacts, Handwriting, Pointer, angle_delta, vertical_scroll_swipe
from .dictation import Dictation, MODEL_DIR as STT_DIR, available as stt_available
from .editing import DictationGesture, Editing
from .fastpath import Trace, active_trace
from .fist import ClipboardGestures, calibrate_fist, default_fist_profile, load_fist_profile
from .fist_beat import train_to_beat
from .game_actions import load_game_bindings
from .hand_pose import HandCommands, HandPoseDecoder, MODEL_PATH as HAND_POSE_MODEL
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
    trace = getattr(band, "trace", None)
    token = active_trace.set(trace)
    try:
        run_desktop(band, args, model)
    finally:
        active_trace.reset(token)
        try:
            if model:
                model.close()
        finally:
            if trace:
                trace.save()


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
    trace = getattr(band, "trace", None)
    writing = not args.mouse_only
    edit_menu = getattr(args, "edit_menu", False)
    speech_directory = getattr(args, "speech_model", None)
    speech_enabled = bool(speech_directory and stt_available(speech_directory))
    fist_path = args.fist_profile
    fist_calibration_path = getattr(args, "fist_calibration_path", fist_path)
    if fist_path and fist_path.suffix.lower() == ".npz":
        if fist_calibration_path == fist_path:
            fist_calibration_path = Path("faustprofil.json")
        fist_model = load_fist_profile(fist_path)
    else:
        fist_model = load_fist_profile(fist_path) if fist_path and fist_path.is_file() else None
    hand_mode = getattr(args, "hand_gestures", "off")
    hand_decoder = None
    personal = hand_mode == "personal67"
    if personal:
        from .personal import Personal
    elif hand_mode != "off":
        if not hasattr(fist_model, "reference"):
            raise ValueError("Für die erweiterten Gesten ist das trainierte EMG-Faustmodell nötig.")
        if not HAND_POSE_MODEL.is_file():
            raise ValueError("Das lokale Modell für die erweiterten Gesten fehlt.")
        hand_decoder = HandPoseDecoder(HAND_POSE_MODEL, fist_model.reference)
        if hand_mode == "active" and not hand_decoder.has_active_detector():
            raise ValueError("Das Handgestenmodell ist für die Übung verfügbar. Für Windows-Befehle fehlt die Prüfung am Band.")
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
    band.start(handwriting=writing, emg=personal or fist_path is not None or scroll_path is not None, direct=args.direct)
    with Desktop(writing=writing, size=args.cursor_size, clipboard=personal or edit_menu or fist_path is not None,
                 dictation=speech_enabled) as desktop:
        pointer = Pointer(desktop, args.gain or desktop.default_gain(), invert_y=args.invert_y,
                          profile=pointer_profile)
        contacts = Contacts(desktop, pointer, *palm, learned_scroll=scroll_profile is not None)
        scroll_grip = ScrollGrip(scroll_profile) if scroll_profile else None
        word_output = WordOutput(desktop) if writing else None
        handwriting_path = getattr(args, "handwriting_profile", None)
        writing_calibration = ()
        if handwriting_path:
            from .writing_profile import load_profile as load_writing_profile
            writing_calibration = load_writing_profile(handwriting_path)
        writer = Handwriting(desktop, Bilingual(frequency), args.word_pause, word_output, writing_calibration)
        speech = KeySpeech()
        speak_keys = sys.stdin is None or getattr(args, "speak_keys", False)
        def announce(label):
            print(label, flush=True)

        popup = editor = None
        if edit_menu:
            from .edit_popup import EditPopup
            popup = EditPopup()
            editor = Editing(desktop, popup, announce)
        dictation = Dictation(desktop, speech_directory, announce) if speech_enabled else None
        speech_gesture = DictationGesture()
        take_selection = editor.fist if editor else None
        clipboard = ClipboardGestures(desktop, fist_model, take_selection) if fist_model is not None else None
        hand_titles = {
            "undo": "Rückgängig", "app-next": "App wechseln", "window-next": "Fenster wechseln",
            "window-close": "Fenster schließen", "desktop": "Desktop anzeigen", "fullscreen": "Vollbild",
            "screenshot": "Screenshot", "volume-up": "Lauter", "volume-down": "Leiser", "cut": "Ausschneiden",
            "select": "Auswählen", "zoom-in": "Vergrößern", "zoom-out": "Verkleinern",
        }

        def dispatch_hand(command):
            if hand_mode == "practice":
                announce(f"Gestenübung: {hand_titles[command]}")
            else:
                sent=desktop.hand_command(command)
                if personal:
                    announce(f"Handgeste {command} " + ("gesendet" if sent else "blockiert"))

        if personal:
            hand_decoder=Personal(fist_model)
        hand_commands = HandCommands(dispatch_hand) if hand_decoder else None
        hand_signal_at = None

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
        if editor:
            desktop.edit_click = lambda side, now: modes.mode == "desktop" and editor.click(side, now)

        def clear_writing():
            nonlocal hand_signal_at
            writer.clear()
            if word_output:
                word_output.clear()
            if clipboard:
                clipboard.clear()
            if hand_commands:
                hand_commands.clear()
                hand_decoder.clear()
                hand_signal_at = None
            if scroll_grip:
                scroll_grip.clear()
            if editor:
                editor.clear()
            if dictation:
                dictation.cancel()
                speech_gesture.clear()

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
        from .shared_studio import MotionWatch, SharedStudio
        motion_watch = MotionWatch()
        shared = SharedStudio(args.shared_studio) if getattr(args, "shared_studio", None) else None
        studio_active = False
        resume_after = 0.
        try:
            while True:
                if stop_requested and stop_requested():
                    return
                now = time.monotonic()
                if shared:
                    requested = shared.requested(now)
                    if requested != studio_active:
                        if calibration:
                            calibration.cancel()
                        modes.switch("desktop", now)
                        contacts.clear()
                        pointer.reset()
                        clear_writing()
                        shared.switch(requested)
                        studio_active = requested
                        resume_after = now + .35
                        print("Studio übernimmt den laufenden BlueZ-Stream." if requested else
                              "Windows nutzt wieder dieselbe BlueZ-Verbindung.", flush=True)
                if hand_commands and hand_signal_at is not None:
                    if now - hand_signal_at > .4:
                        hand_commands.clear()
                        if personal:hand_decoder.clear(keep_copy=True)
                        else:hand_decoder.clear()
                        hand_signal_at = None
                    elif enabled and modes.mode == "desktop" and not writer.writing:
                        hand_commands.tick(now)
                        hand_commands.chord(hand_commands.contacts, now)
                if motion_watch.check(now, last_orientation, band.send):
                    raise BandError("Das Band liefert keine Ausrichtungsdaten mehr.")
                hotkey = desktop.hotkey()
                if studio_active and hotkey != "pause":
                    hotkey = None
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
                ready_for_edit = enabled and live_orientation and modes.mode == "desktop" and not calibrating and not studio_active
                if dictation:
                    dictation.tick(ready_for_edit)
                if editor and ready_for_edit and not (dictation and dictation.active()):
                    editor.tick(now, contacts.pressed_at is None and not writer.writing)
                elif editor:
                    editor.clear()
                if scroll_grip and modes.mode == "desktop" and not calibrating:
                    contacts.set_scroll_grip(scroll_grip.tick(now), now)
                desktop.cursor(ready_for_edit)
                if (connected and not calibrating and modes.mode == "desktop"
                        and sys.stdin is not None and sys.stdin.isatty() and msvcrt.kbhit()):
                    key = msvcrt.getwch().lower()
                    if key == "y":
                        contacts.clear()
                        pointer.invert_y = not pointer.invert_y
                        print("Y-Achse invertiert." if pointer.invert_y else "Y-Achse normal.", flush=True)
                    if key in ("+", "-"):
                        change = 4 if key == "+" else -4
                        contacts.pointer.gain = max(6, min(80, contacts.pointer.gain + change))
                        print(f"Zeigerempfindlichkeit: {contacts.pointer.gain:g} Pixel pro Grad.", flush=True)
                    if key == "k" and fist_calibration_path:
                        contacts.clear()
                        clear_writing()
                        band.send("writing-off")
                        model_requested = False
                        try:
                            train_to_beat(band, fist_calibration_path)
                            clipboard = ClipboardGestures(desktop, load_fist_profile(fist_calibration_path), take_selection)
                            print("Faust und offene Hand sind jetzt aktiv.", flush=True)
                        except RuntimeError as exc:
                            print(f"Nelloz: {exc}", flush=True)
                        finally:
                            last_orientation = time.monotonic()
                    if key == "j" and clipboard:
                        if clipboard.practice_until:
                            clipboard.clear()
                            announce("Faustübung beendet.")
                        else:
                            clipboard.practice(now)
                            announce("Faustübung für 30 Sekunden. Locker, Faust, Hand öffnen. J beendet.")
                    if key == "v" and profile_path:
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
                focus = (desktop.focus() if writing and enabled and not studio_active and modes.mode == "desktop"
                         and not calibrating else None)
                want_model = (studio_active and live_emg and writing) or (focus is not None and not (dictation and dictation.active()))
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
                if trace:
                    trace.start_event(event)
                try:
                    kind = event["type"]
                    if not connected and kind in ("studio-searching", "studio-connecting"):
                        start = now
                        if getattr(band, "report", None):
                            band.report("BlueZ sucht." if kind == "studio-searching" else "BlueZ verbindet das Band.")
                        continue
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
                        if fist_model is not None and fist_path.suffix.lower() == ".npz":
                            announce("Faust und Öffnen aktiv. J startet die Faustübung.")
                        elif fist_calibration_path and clipboard is None:
                            print("K im Nelloz-Terminal startet das Faust-Beattraining.", flush=True)
                        elif clipboard:
                            announce("J im Nelloz-Terminal startet die Faustübung.")
                        if dictation:
                            announce("Diktat im leeren Textfeld mit Daumen links, rechts, links.")
                        if hand_commands:
                            announce("Erweiterte Handgesten im Übungsmodus." if hand_mode == "practice"
                                     else "Erweiterte Handgesten aktiv.")
                        if profile_path:
                            print("V kalibriert die Zeigerachsen im laufenden Terminal.", flush=True)
                        if scroll_path and not scroll_grip:
                            print("Strg+Alt+R kalibriert den Drei-Finger-Griff fürs Mausrad.", flush=True)
                    if kind == "orientation" and connected:
                        last_orientation = received
                        if not live_orientation:
                            live_orientation = True
                            print("Band verbunden, Ausrichtung live. " + ("Alt+S pausiert." if enabled else "Pausiert. Alt+S setzt fort.") + " Strg+Alt+K Tastatur, Strg+Alt+G Spiel.",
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
                    if studio_active:
                        shared.feed(received, event)
                        continue
                    if received < resume_after:
                        continue
                    if kind == "gesture" and modes.game_release(event):
                        continue
                    if not enabled or not connected or now - received > 0.18:
                        continue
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
                    if (kind == "scores" and want_model and
                            (writer.writing or contacts.pressed_at is None and received - contacts.last_edge > .19)):
                        writer.push(event["scores"], received, focus)
                    if writer.writing and not was_writing:
                        contacts.clear()
                        if clipboard:
                            clipboard.reset_detection()
                        if hand_commands:
                            hand_commands.clear()
                            if personal:hand_decoder.clear(keep_copy=True)
                            else:hand_decoder.clear()
                            hand_signal_at = None
                    was_writing = writer.writing
                    if kind == "gesture":
                        if personal and not event.get("synthetic"):
                            hand_decoder.blocked=received+.45
                            hand_decoder.confirm=None
                            hand_decoder.grip_until=0
                            hand_commands.knob=False
                        if (hand_commands and modes.mode == "desktop" and not writer.writing
                                and hand_commands.hardware(event, received) and hand_mode == "active"):
                            continue
                        if modes.mode == "desktop" and editor and (
                                editor.dismiss_gesture(event) or editor.middle(event, received)):
                            continue
                        if modes.mode == "desktop" and dictation:
                            if dictation.active() or desktop.empty_focus():
                                if speech_gesture.feed(event, received) and dictation.toggle():
                                    writer.clear()
                                    if word_output:
                                        word_output.clear(focus)
                                    if editor:
                                        editor.clear()
                                    continue
                            else:
                                speech_gesture.clear()
                        mouse_action = starts_mouse_action(event) or (
                            modes.mode == "desktop" and vertical_scroll_swipe(event) != 0)
                        target_mode = modes.gesture_mode(event, received)
                        if target_mode:
                            modes.switch(target_mode, received)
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
                        if hand_commands and kind == "orientation" and modes.mode == "desktop":
                            hand_commands.motion(event["values"], received)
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
                        if hand_commands:
                            previous_sequence = hand_decoder.signal.sequence
                            if previous_sequence is not None and event.get("sequence") != previous_sequence + 1:
                                hand_commands.clear()
                            hand_signal_at = received
                            if personal:
                                hand_decoder.route(event,received,hand_commands,contacts,desktop)
                                continue
                            poses = hand_decoder.decode(hand_decoder.feed(event), practice=hand_mode == "practice")
                            hand_commands.feed(poses, received, palm_up=contacts.roll_up,
                                               held_fingers=hand_commands.contacts,
                                               pointer_moving=contacts.pressed_at is not None)
                        if clipboard:
                            if contacts.pressed_at is not None or received - contacts.last_edge < .18:
                                clipboard.reset_detection()
                            else:
                                action = clipboard.feed(event, received)
                                if action:
                                    announce({"copied": "Auswahl in der Zwischenablage.", "pasted": "Eingefügt.",
                                              "practice-rest": "Lockere Hand erkannt.", "practice-fist": "Faust erkannt.",
                                              "practice-open": "Offene Hand erkannt.",
                                              "practice-ended": "Faustübung beendet."}[action])
                finally:
                    if trace:
                        trace.end_event()
        finally:
            if shared:
                shared.switch(False)
            if personal:
                hand_decoder.close()
            if calibration:
                calibration.cancel()
            modes.switch("desktop", time.monotonic())
            speech.close()
            if word_output:
                word_output.close()
            if clipboard:
                clipboard.clear()
            if popup is not None:
                desktop.edit_click = None
                popup.destroy()
            if dictation:
                dictation.close()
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
    for name in ("run", "doctor", "calibrate", "calibrate-fist", "train-fist", "calibrate-pointer"):
        current = sub.add_parser(name, help={
            "run": "Maus und Handschrift einschalten",
            "doctor": "Live-Signale prüfen, ohne Windows-Eingabe",
            "calibrate": "Normale und umgedrehte Handfläche kalibrieren",
            "calibrate-fist": "Faust und offene Hand für die Zwischenablage kalibrieren",
            "train-fist": "Faust und Öffnen im langsamen Beat trainieren",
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
    running.add_argument("--edit-menu", action=argparse.BooleanOptionalAction, default=True,
                         help="Bearbeitungsmenü bei Auswahl und Gestenkürzel")
    running.add_argument("--speech-model", type=Path, default=STT_DIR,
                         help="Ordner mit lokalem Parakeet-Modell")
    running.add_argument("--handwriting-profile", type=Path, help="Geprüftes persönliches Studio-Profil für Handschrift")
    running.add_argument("--fastpath-trace", type=Path, help="Windows-/WSL-Latenzen als JSON erfassen")
    running.add_argument("--lfm-dir", type=Path, default=MODEL_DIR, help="Ordner mit lokalem LFM3-Modell")
    running.add_argument("--gain", type=float, help="Zeigerpixel pro Grad. Standard richtet sich nach Bildschirmbreite")
    running.add_argument("--invert-y", action="store_true", help="Vertikale Zeigerbewegung umkehren")
    running.add_argument("--cursor-size", type=int, default=48, choices=range(28, 97), metavar="28–96")
    running.add_argument("--word-pause", type=float, default=.52, help="Wortende nach so vielen Sekunden")
    running.add_argument("--profile", type=Path, help="Mit calibrate gespeichertes Handflächenprofil")
    running.add_argument("--fist-profile", type=Path,
                         help="Ein anderes Profil für Faust und Öffnen verwenden")
    running.add_argument("--hand-gestures", choices=("off", "practice", "active", "personal67"), default="off",
                         help="Erweiterte experimentelle Gesten ansagen oder Windows-Aktionen senden")
    running.add_argument("--pointer-profile", type=Path, default=Path("zeigerprofil.json"),
                         help="Zeigerprofil laden oder im laufenden Terminal mit V kalibrieren")
    running.add_argument("--scroll-profile", type=Path, default=Path("scrollprofil.json"),
                         help="Mausradprofil laden oder mit Strg+Alt+R kalibrieren")
    running.add_argument("--game-gain", type=float, default=12, help="Relative Mausbewegung je Grad im Spielmodus")
    running.add_argument("--game-bindings", type=Path, default=Path("spielbelegung.json"),
                         help="JSON-Datei für die Tasten der vier Daumenwische")
    running.add_argument("--speak-keys", action="store_true", help="Ausgewählte Tastaturtasten laut vorlesen")
    sub.choices["calibrate"].add_argument("--profile", type=Path, default=Path("bandprofil.json"))
    sub.choices["calibrate-fist"].add_argument("--profile", type=Path, default=Path("faustprofil.json"))
    sub.choices["train-fist"].add_argument("--profile", type=Path, default=Path("faustprofil.json"))
    sub.choices["calibrate-pointer"].add_argument("--profile", type=Path, default=Path("zeigerprofil.json"))
    args = parser.parse_args(argv)
    if args.action == "run" and not ((args.gain is None or 1 <= args.gain <= 80)
                                      and 1 <= args.game_gain <= 80 and 0.35 <= args.word_pause <= 3):
        parser.error("--gain und --game-gain müssen 1 bis 80, --word-pause 0.35 bis 3 sein.")
    try:
        if args.action == "lfm-check":
            model_check(args.lfm_dir)
            return 0
        report_path = getattr(args, "fastpath_trace", None)
        with Band(args.distro, args.user, args.usb, args.firmware, args.name, args.address,
                  trace=Trace(report_path) if report_path else None) as band:
            if args.action == "doctor":
                doctor(band, args)
            elif args.action == "calibrate":
                band.start(direct=args.direct)
                calibrate(band, args.profile)
            elif args.action == "calibrate-fist":
                band.start(emg=True, direct=args.direct)
                calibrate_fist(band, args.profile)
            elif args.action == "train-fist":
                band.start(emg=True, direct=args.direct)
                train_to_beat(band, args.profile)
            elif args.action == "calibrate-pointer":
                band.start(direct=args.direct)
                calibrate_pointer(band, args.profile)
            else:
                if args.fist_profile is None:
                    args.fist_calibration_path = Path("faustprofil.json")
                    args.fist_profile = default_fist_profile(args.fist_calibration_path)
                run(band, args)
    except KeyboardInterrupt:
        print("\nNelloz wurde beendet.")
    except (RuntimeError, ValueError, OSError, EOFError) as exc:
        print(f"Nelloz: {exc or 'Die Bandverbindung wurde beendet.'}", file=sys.stderr)
        return 1
    return 0
