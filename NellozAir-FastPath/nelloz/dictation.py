"""Short, explicitly started, local microphone sessions."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event


MODEL_DIR = Path(__file__).resolve().parents[1] / ".stt" / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
MODEL_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")


def available(directory):
    return all((directory / name).is_file() for name in MODEL_FILES)


def recognizer(directory):
    import sherpa_onnx
    encoder, decoder, joiner, tokens = (str(directory / name) for name in MODEL_FILES)
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=encoder, decoder=decoder, joiner=joiner, tokens=tokens, model_type="nemo_transducer",
        provider="cpu", num_threads=3, decoding_method="greedy_search",
    )


def transcribe(model, waveform, rate):
    stream = model.create_stream()
    stream.accept_waveform(rate, waveform)
    model.decode_stream(stream)
    return " ".join(stream.result.text.split()).strip()


def record(model, stop, cancelled):
    import numpy as np
    import sounddevice as sd

    rate = 16000
    try:
        sd.check_input_settings(samplerate=rate, channels=1, dtype="float32")
    except sd.PortAudioError:
        rate = round(sd.query_devices(kind="input")["default_samplerate"])
    block = max(1, round(rate * .02))
    lead = deque(maxlen=13)
    chunks = []
    floor = .001
    voiced = quiet = onset = 0
    with sd.InputStream(samplerate=rate, channels=1, dtype="float32", blocksize=block) as mic:
        for index in range(650):
            if cancelled.is_set() or stop.is_set():
                break
            data, overflow = mic.read(block)
            if overflow:
                # The input stream cannot provide a reliable complete clip.
                return ""
            samples = data[:, 0].copy()
            rms = float(np.sqrt(np.mean(samples * samples)))
            above = rms > max(.005, floor * 3.)
            if not chunks:
                lead.append(samples)
                onset = onset + 1 if above else 0
                if onset < 3:
                    if not above:
                        floor = .94 * floor + .06 * rms
                    if index >= 250:
                        break
                    continue
                chunks.extend(lead)
                voiced = onset
            else:
                chunks.append(samples)
                voiced += above
                quiet = 0 if above else quiet + 1
                if quiet >= 48:
                    break
    if cancelled.is_set() or voiced < 8:
        return ""
    tail = max(0, quiet - 11)
    audio = np.concatenate(chunks[:-tail] if tail else chunks)
    return transcribe(model, audio, rate)


class Dictation:
    def __init__(self, desktop, directory, announce):
        self.desktop = desktop
        self.announce = announce
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nelloz-dictation")
        self.engine = self.executor.submit(recognizer, directory)
        self.session = None

    def active(self):
        return self.session is not None

    def toggle(self):
        if self.session is not None:
            self.session[1].set()
            return True
        focus = self.desktop.empty_focus()
        if focus is None or not self.desktop.begin_dictation(focus):
            return False
        if not self.engine.done():
            self.announce("Parakeet lädt noch. Geste in Kürze wiederholen.")
            return True
        try:
            model = self.engine.result()
        except Exception as error:
            self.announce(f"Diktat konnte nicht geladen werden: {error}")
            return True
        stop, cancelled = Event(), Event()
        self.session = (focus, stop, cancelled, self.executor.submit(record, model, stop, cancelled))
        self.announce("Diktat hört zu. Sprechpause oder dieselbe Geste beendet die Aufnahme.")
        return True

    def tick(self, allowed):
        if self.session is None:
            return
        focus, _, cancelled, work = self.session
        if not allowed or self.desktop.empty_focus() != focus:
            cancelled.set()
        if not work.done():
            return
        self.session = None
        try:
            text = work.result()
        except Exception as error:
            self.announce(f"Mikrofon oder Diktat konnte nicht verwendet werden: {error}")
            return
        if not cancelled.is_set() and text and self.desktop.empty_focus() == focus and self.desktop.write_dictation(text, focus):
            self.announce("Diktat eingefügt.")
        elif not cancelled.is_set() and text:
            self.announce("Diktat wurde nicht eingefügt. Prüfe das ursprüngliche leere Textfeld.")
        elif not cancelled.is_set():
            self.announce("Kein Text erkannt.")

    def cancel(self):
        if self.session is not None:
            self.session[2].set()

    def close(self):
        self.cancel()
        self.executor.shutdown(wait=False, cancel_futures=True)
