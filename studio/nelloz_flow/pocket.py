"""Local training rounds and real sEMG input for Nelloz Pocket."""

from contextlib import contextmanager, closing
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from secrets import SystemRandom
import sqlite3
import subprocess
import sys
from threading import Lock
from unicodedata import normalize
from uuid import uuid4

import numpy as np

from studio_semg import FRAME_SAMPLES, PERIOD_US
from . import pocket_code as code, pocket_one_finger, signal
from .pocket_decoder import decode_events
from .pocket_event_signal import DIRECT_MARGIN, DIRECT_THRESHOLD, EventGate, EventWeights, contact_gaps
from .morse import ContactGate
from .pocket_peak import CONSERVATIVE_THRESHOLD, PeakGate
from . import pocket_rhythm as rhythm
from .pocket_signal import LOCAL, MIN_SAMPLES, PocketModel, fit_window


POSTURES = ("frei", "tasche-sitzend", "tasche-stehend", "tasche-gehend")
ROLES = ("train", "test")
WINDOW_MS = 840
PER_LABEL = 8
SHORT_PER_LABEL = 4
SHORT_LABELS = LOCAL[:3]
RANDOM = SystemRandom()
TEXT_TRIAL_WORDS = 100


def short_training_rounds(db):
    length = len(SHORT_LABELS) * SHORT_PER_LABEL
    rows = db.execute("SELECT r.id,r.posture,r.donning,r.cues,count(t.position) FROM rounds AS r "
                      "JOIN takes AS t ON t.round_id=r.id WHERE r.role='train' "
                      "GROUP BY r.id ORDER BY r.created DESC,r.rowid DESC").fetchall()
    return [(ident, posture, donning) for ident, posture, donning, schedule, count in rows
            if count == length == len(json.loads(schedule))]


def lesson(language, mode, word=None):
    if mode == "sprint-own":
        text = normalize("NFC", word.strip().replace("’", "'")) if isinstance(word, str) else ""
        if not text or len(text) > 60 or not all(char.lower() in code.LETTERS for char in text):
            raise ValueError("Gib ein Wort mit deutschen oder englischen Buchstaben ein. Ziffern und Bindestriche gehen auch.")
        parts = list(code.literal_parts(text, code.sprint_book(language), code.sprint_letters()))
        return {"text": text, "steps": [{"text": label, "words": int(i == len(parts) - 1), "literal": True, "code": marks}
                                         for i, (label, marks) in enumerate(parts)]}
    if mode == "sprint":
        vocabulary = code.sprint_book(language)
        phrases = RANDOM.sample([phrase for phrase in vocabulary if not phrase.startswith("<")], 5)
        return {"text": " / ".join(phrases), "steps": [
            {"text": phrase, "code": vocabulary[phrase], "words": len(phrase.split()), "literal": False}
            for phrase in phrases]}
    sprint_open = mode == "sprint-open"
    vocabulary = code.sprint_book(language) if sprint_open else code.book(language)
    if mode == "codes":
        example = RANDOM.choice([word for word, action in vocabulary.items()
                                 if not word.startswith("<") and " " not in word and len(action) <= 3])
        target = [example]
    else:
        held_out = code.corpus(language)[1]
        for target in RANDOM.sample(held_out, min(160, len(held_out))):
            if 4 <= len(target) <= 8 and (mode in ("open", "sprint-open") or all(word in vocabulary for word in target)):
                break
        else:
            target = ("ich", "bin", "gleich", "da") if language == "de" else ("i", "will", "be", "there")
    return {"text": " ".join(target), "steps": code.sentence_plan(target, vocabulary,
                                                                  code.sprint_letters() if sprint_open else code.LITERAL)}


def trial_prompt(language, mode, long):
    if not long:
        return lesson(language, mode)["text"]
    if mode == "sprint":
        choices = code.SPRINT.get(language)
        if choices is None:
            raise ValueError("Wähle Deutsch oder Englisch.")
        choices = RANDOM.sample(choices, len(choices))
    else:
        _, held_out = code.corpus(language)
        choices = [" ".join(line) for line in RANDOM.sample(held_out, min(160, len(held_out)))]
    available = {0: ()}
    for passage in choices:
        length = len(code.words(passage))
        for count, picked in tuple(available.items()):
            if count + length <= TEXT_TRIAL_WORDS:
                available.setdefault(count + length, (*picked, passage))
        if TEXT_TRIAL_WORDS in available:
            return " / ".join(available[TEXT_TRIAL_WORDS])
    raise ValueError("Aus dieser Auswahl ließ sich kein vollständiger Testtext mit 100 Wörtern bilden.")


class PocketLab:
    def __init__(self, path, band, beat_dir=None):
        self.path, self.band = Path(path), band
        self.path.mkdir(exist_ok=True, parents=True)
        self.database = self.path / "pocket.sqlite3"
        self.lock = Lock()
        self.live = None
        self.models = {}
        self.trainer = None
        self.beat_dir = beat_dir
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS rounds (
                    id TEXT PRIMARY KEY, posture TEXT NOT NULL, role TEXT NOT NULL,
                    donning TEXT NOT NULL, created INTEGER NOT NULL, cues TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS takes (
                    round_id TEXT NOT NULL REFERENCES rounds(id), position INTEGER NOT NULL,
                    cue_ms INTEGER NOT NULL, label TEXT NOT NULL, raw BLOB NOT NULL,
                    PRIMARY KEY (round_id, position)
                );
                CREATE TABLE IF NOT EXISTS cue_spans (
                    round_id TEXT NOT NULL, position INTEGER NOT NULL, start_ms INTEGER NOT NULL,
                    had_activation INTEGER NOT NULL, raw BLOB NOT NULL,
                    PRIMARY KEY (round_id, position),
                    FOREIGN KEY (round_id, position) REFERENCES takes(round_id, position)
                );
                CREATE TABLE IF NOT EXISTS cue_rest (
                    round_id TEXT NOT NULL, position INTEGER NOT NULL, start_ms INTEGER NOT NULL, raw BLOB NOT NULL,
                    PRIMARY KEY (round_id, position)
                );
                CREATE TABLE IF NOT EXISTS text_trials (
                    id TEXT PRIMARY KEY, source TEXT NOT NULL, posture TEXT NOT NULL,
                    mode TEXT NOT NULL, text TEXT NOT NULL, created INTEGER NOT NULL,
                    written TEXT, report TEXT
                );
                CREATE TABLE IF NOT EXISTS rhythm_trials (
                    id TEXT PRIMARY KEY, posture TEXT NOT NULL, pattern TEXT NOT NULL, interval INTEGER NOT NULL,
                    start_ms INTEGER NOT NULL, raw BLOB, report TEXT
                );
                CREATE TABLE IF NOT EXISTS band_text_evidence (
                    trial_id TEXT PRIMARY KEY, detector TEXT NOT NULL, received_frames INTEGER NOT NULL,
                    events TEXT NOT NULL
                );
            """)

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.database)) as db, db:
            yield db

    def health(self):
        with self.connect() as db:
            stats = [{"posture": p, "role": r, "takes": count} for p, r, count in db.execute(
                "SELECT posture, role, count(*) FROM takes JOIN rounds ON rounds.id=takes.round_id "
                "GROUP BY posture, role ORDER BY posture, role")]
            rhythm_trials = db.execute("SELECT count(*) FROM rhythm_trials WHERE report IS NOT NULL").fetchone()[0]
            quiet_rhythm_trials = db.execute("SELECT count(*) FROM rhythm_trials WHERE pattern='quiet' "
                                             "AND raw IS NOT NULL AND report IS NOT NULL").fetchone()[0]
            clocked_text_trials = db.execute(
                "SELECT count(*) FROM rhythm_trials WHERE raw IS NOT NULL AND report IS NOT NULL "
                "AND pattern IN (?, ?, ?, ?)", rhythm.LONG_CLOCKED_TEXT
            ).fetchone()[0]
            clocked_short_text_trials = db.execute(
                "SELECT count(*) FROM rhythm_trials WHERE raw IS NOT NULL AND report IS NOT NULL "
                "AND pattern IN (?, ?, ?, ?)", rhythm.SHORT_CLOCKED_TEXT
            ).fetchone()[0]
            clocked_guided_text_trials = db.execute(
                "SELECT count(*) FROM rhythm_trials WHERE raw IS NOT NULL AND report IS NOT NULL "
                "AND pattern IN (?, ?, ?, ?)", rhythm.GUIDED_CLOCKED_TEXT
            ).fetchone()[0]
            one_finger_text_trials = db.execute(
                "SELECT count(*) FROM rhythm_trials WHERE raw IS NOT NULL AND report IS NOT NULL "
                "AND pattern IN ('one-pilot-phrase-de-50', 'one-pilot-phrase-en-50')"
            ).fetchone()[0]
            verified_text_trials = db.execute("SELECT count(*) FROM band_text_evidence").fetchone()[0]
            short_rounds = len(short_training_rounds(db))
            mixed_rounds = dict(db.execute("SELECT posture,count(*) FROM rhythm_trials "
                                           "WHERE pattern='transitions' AND raw IS NOT NULL AND report IS NOT NULL "
                                           "GROUP BY posture").fetchall())
        trained = sum(row["takes"] for row in stats if row["role"] == "train")
        status = self.trainer.poll() if self.trainer is not None else None
        return {"band": self.band.status(), "model": (self.path / "pocket-tcn.npz").is_file(),
                "sprint_model": (self.path / "pocket-tcn-sprint.npz").is_file(), "reports": stats,
                "candidate": (self.path / "pocket-candidate.npz").is_file(),
                "sprint_candidate": (self.path / "pocket-candidate-sprint.npz").is_file(),
                "peak_sprint": (self.path / "pocket-peak-sprint.npz").is_file(),
                "peak_sprint_candidate": (self.path / "pocket-candidate-peak-sprint.npz").is_file(),
                "meta_peak_sprint": (self.path / "pocket-meta-peak-sprint.npz").is_file(),
                "direct_sprint": (self.path / "pocket-direct-sprint.npz").is_file(),
                "direct_sprint_candidate": (self.path / "pocket-candidate-direct-sprint.npz").is_file(),
                "direct_meta_sprint": (self.path / "pocket-direct-meta-sprint.npz").is_file(),
                "direct_meta_personal_sprint": (self.path / "pocket-direct-meta-personal-sprint.npz").is_file(),
                "direct_meta_transition_sprint": (self.path / "pocket-direct-meta-transition-sprint.npz").is_file(),
                "rhythm_trials": rhythm_trials, "verified_text_trials": verified_text_trials,
                "quiet_rhythm_trials": quiet_rhythm_trials,
                "clocked_text_trials": clocked_text_trials, "one_finger_text_trials": one_finger_text_trials,
                "clocked_short_text_trials": clocked_short_text_trials,
                "clocked_guided_text_trials": clocked_guided_text_trials,
                "short_rounds": short_rounds, "mixed_rounds": mixed_rounds,
                "train_windows": trained, "training": self.trainer is not None and status is None,
                "training_exit": status}

    def fit(self, short=False):
        with self.lock:
            if self.trainer is not None and self.trainer.poll() is None:
                return {"started": False}
            with self.connect() as db:
                count = db.execute("SELECT count(*) FROM takes JOIN rounds ON rounds.id=takes.round_id "
                                   "WHERE rounds.role='train'").fetchone()[0]
                ready = not short or bool(short_training_rounds(db))
            if count == 0:
                raise ValueError("Erfasse zuerst neue Pocket-Trainingskontakte.")
            if not ready:
                raise ValueError("Für die Kurzkalibrierung fehlt eine vollständige Sprint-Runde.")
            command = ["--root", str(self.path), "--short-fit" if short else "--fit"]
            if self.beat_dir is not None and self.beat_dir.is_dir():
                command.extend(("--beat", str(self.beat_dir)))
            self.start_training("nelloz_flow.pocket_rounds", command)
        return {"started": True}

    def fit_transitions(self, posture):
        if posture not in POSTURES:
            raise ValueError("Wähle die Haltung der Mischrunde.")
        with self.lock:
            if self.trainer is not None and self.trainer.poll() is None:
                return {"started": False}
            with self.connect() as db:
                saved = db.execute("SELECT 1 FROM rhythm_trials WHERE pattern='transitions' AND posture=? "
                                   "AND raw IS NOT NULL AND report IS NOT NULL LIMIT 1", (posture,)).fetchone()
            if saved is None:
                raise ValueError("Speichere zuerst eine Mischrunde in dieser Haltung.")
            self.start_training("nelloz_flow.pocket_live_calibration", [
                "--root", str(self.path), "--transitions", posture,
                "--report", str(self.path / "transition-calibration.json"),
                "--save", str(self.path / "pocket-direct-meta-transition-sprint.npz")])
        return {"started": True}

    def start_training(self, module, args):
        executable = self.path.parent / "nelloz-transfer" / ".venv" / "Scripts" / "python.exe"
        if not executable.is_file():
            executable = Path(sys.executable)
        command = [str(executable), "-B", "-u", "-m", module, *args]
        with (self.path / "pocket-training.log").open("ab") as log:
            self.trainer = subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1],
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    def new_round(self, posture, role, donning, short=False):
        if posture not in POSTURES or role not in ROLES or not isinstance(donning, str) or not 1 <= len(donning.strip()) <= 60:
            raise ValueError("Wähle Haltung, Runde und Sitz des Bands.")
        if not self.band.status()["live"]:
            raise ValueError("Verbinde das Band, um Rohdaten aufzunehmen.")
        donning = donning.strip()
        cues = []
        for _ in range(SHORT_PER_LABEL if short else PER_LABEL):
            order = list(SHORT_LABELS if short else LOCAL)
            RANDOM.shuffle(order)
            if cues and order[0] == cues[-1]:
                order[0], order[1] = order[1], order[0]
            cues.extend(order)
        ident = uuid4().hex
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT role FROM rounds WHERE donning=? AND role<>?", (donning, role)).fetchone()
            if previous:
                raise ValueError("Dieser Sitz ist bereits der anderen Datenrolle zugeordnet. Lege das Band neu an.")
            db.execute("INSERT INTO rounds VALUES (?, ?, ?, ?, ?, ?)",
                       (ident, posture, role, donning, signal.unix_ms(), json.dumps(cues)))
        return {"id": ident, "cues": cues}

    def text_trial(self, language, mode, source, posture, live_id=None, long=False):
        if source not in ("band", "keys") or posture not in POSTURES or mode not in ("sprint", "open", "sprint-open"):
            raise ValueError("Wähle Eingabe, Haltung und Textart.")
        prompt = trial_prompt(language, mode, long)
        ident = uuid4().hex
        with self.lock:
            started = signal.unix_ms()
            if source == "band":
                active = self.live
                if (active is None or active["id"] != live_id or active["sprint"] != mode.startswith("sprint")
                        or active.get("challenge")):
                    raise ValueError("Für den sEMG-Tempotest fehlt eine passende laufende Bandaufnahme.")
                active["challenge"] = {"id": ident, "language": language, "events": [], "frames": 0,
                                       "started": started}
            with self.connect() as db:
                db.execute("INSERT INTO text_trials (id,source,posture,mode,text,created) VALUES (?, ?, ?, ?, ?, ?)",
                           (ident, source, posture, mode, prompt, started))
        return {"id": ident, "text": prompt, "words": len(code.words(prompt))}

    def score_text(self, ident, written, elapsed):
        if not isinstance(written, str) or len(written) > 4000 or type(elapsed) not in (int, float) or not .1 <= elapsed <= 3600:
            raise ValueError("Ungültige Testeingabe.")
        with self.lock, self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT text, report, created, source FROM text_trials WHERE id=?", (ident,)).fetchone()
            if not row:
                raise ValueError("Dieser Tempotest wurde geschlossen.")
            if row[1]:
                return json.loads(row[1])
            server_elapsed = (signal.unix_ms() - row[2]) / 1000
            if elapsed > server_elapsed + 1.5:
                raise ValueError("Die Zeitmessung liegt außerhalb des Tests.")
            if row[3] == "band":
                task = self.live
                evidence = task.get("challenge") if task else None
                if evidence is None or evidence["id"] != ident or not evidence["frames"] or not .1 <= server_elapsed <= 3600:
                    raise ValueError("Für den Tempotest fehlt der laufende sEMG-Mitschnitt.")
                written = decode_events(evidence["events"], evidence["language"], task["sprint"])
                elapsed = server_elapsed
            report = code.text_score(row[0], written, elapsed)
            if row[3] == "band":
                report.update(transcript=written, detector=task["detector"], band_frames=evidence["frames"],
                              model=task.get("model_name"), model_sha256=task.get("model_hash"),
                              filter_gap_blocks=task.get("filter_gap_blocks"),
                              filter_same_finger_blocks=task.get("filter_same_finger_blocks"),
                              band_gaps=sum(event["label"] == "gap" for event in evidence["events"]))
                db.execute("INSERT INTO band_text_evidence VALUES (?, ?, ?, ?)",
                           (ident, task["detector"], evidence["frames"], json.dumps(evidence["events"], allow_nan=False)))
                task.pop("challenge")
            db.execute("UPDATE text_trials SET written=?, report=? WHERE id=?", (written, json.dumps(report), ident))
        return report

    def collect(self, ident, position, at):
        if type(position) is not int or type(at) is not int or not 0 <= position < len(LOCAL) * PER_LABEL:
            raise ValueError("Die Aufnahmezeit oder Nummer des Versuchs ist ungültig.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT created, cues, role FROM rounds WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise ValueError("Starte zuerst eine Aufnahmerunde.")
            if db.execute("SELECT 1 FROM takes WHERE round_id=? AND position=?", (ident, position)).fetchone():
                return {"saved": True}
            schedule = json.loads(row[1])
            if position >= len(schedule):
                raise ValueError("Dieser Versuch liegt außerhalb der Runde.")
            label = schedule[position]
            if not row[0] <= at or not WINDOW_MS <= signal.unix_ms() - at <= 5500:
                raise ValueError("Das Zeitfenster ist abgelaufen. Wiederhole die Geste.")
            collision = db.execute("SELECT 1 FROM takes WHERE abs(cue_ms-?) < ?", (at, WINDOW_MS + 220)).fetchone()
            if collision:
                raise ValueError("Lass zwischen zwei Aufnahmen kurz locker.")
            quiet = signal.read_span(self.band, at - 1100, at - 45)
            span = signal.read_span(self.band, at - 65, at + WINDOW_MS)
            signal.verify_signal(span.samples)
            activated = False
            if label == "rest":
                start = len(span.samples) // 2
            else:
                baseline = signal.noise_profile(quiet.samples)
                activity = signal.motion_scores(span.samples, baseline)
                hits = np.where(np.convolve(activity >= 1.30, np.ones(3), mode="same") >= 2)[0]
                activated = bool(hits.size)
                if not activated and row[2] == "train":
                    raise ValueError("Zu wenig Bewegung erfasst. Wiederhole den Kontakt.")
                start = max(0, (int(hits[0]) - 3) * signal.HOP) if activated else len(span.samples) // 2
            start = min(start, len(span.samples) - MIN_SAMPLES)
            raw = span.samples[start:start + MIN_SAMPLES].astype("<u2")
            db.execute("INSERT INTO takes VALUES (?, ?, ?, ?, ?)", (ident, position, at, label, raw.tobytes()))
            db.execute("INSERT INTO cue_spans VALUES (?, ?, ?, ?, ?)", (ident, position, span.start_ms,
                       int(activated), span.samples.astype("<u2").tobytes()))
            db.execute("INSERT INTO cue_rest VALUES (?, ?, ?, ?)", (ident, position, quiet.start_ms,
                       quiet.samples.astype("<u2").tobytes()))
        return {"saved": True, "weak": label != "rest" and not activated}

    def rhythm_start(self, posture, pattern, interval):
        if posture not in POSTURES or type(interval) is not int or interval not in rhythm.BEAT_INTERVALS:
            raise ValueError("Wähle Haltung, Rhythmus und Tempo.")
        if rhythm.is_text_trial(pattern) and interval != rhythm.text_interval(pattern):
            tempo = f"{1000 / rhythm.text_interval(pattern):.1f}".replace(".", ",")
            raise ValueError(f"Dieser Tempotest läuft mit {tempo} Taktschlägen pro Sekunde.")
        ident = uuid4().hex
        cues, phrase, blocks = rhythm.scheduled(pattern, ident)
        if not self.band.status()["live"]:
            raise ValueError("Verbinde das Band für den Rhythmustest.")
        if rhythm.finger_pair(pattern)[1] == "ring" and not (self.path / "pocket-direct-index-ring.npz").is_file():
            raise ValueError("Das Vergleichsmodell für den Ringfinger fehlt.")
        first_cue = signal.unix_ms() + 3250
        with self.connect() as db:
            db.execute("INSERT INTO rhythm_trials (id,posture,pattern,interval,start_ms) VALUES (?, ?, ?, ?, ?)",
                       (ident, posture, pattern, interval, first_cue))
        duration = rhythm.QUIET_MS if pattern == "quiet" else interval * (len(cues) - 1)
        result = {"id": ident, "start_ms": first_cue, "interval": interval, "cues": cues,
                  "duration_ms": duration, "phrase": phrase}
        if rhythm.has_one_finger_pilot(pattern):
            result["pilot_count"] = len(pocket_one_finger.PILOT)
        if blocks:
            single = rhythm.is_one_finger(pattern)
            result.update(phrases=[entry["text"] for entry in blocks],
                          expected_words=rhythm.text_words(pattern),
                          guided=pattern in rhythm.GUIDED_CLOCKED_TEXT,
                          phrase_beats=pocket_one_finger.BEATS if single else 4)
        return result

    def rhythm_finish(self, ident):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT posture,pattern,interval,start_ms,report FROM rhythm_trials WHERE id=?",
                             (ident,)).fetchone()
            if row is None:
                raise ValueError("Starte zuerst einen Rhythmustest.")
            posture, pattern, interval, first, saved = row
            if saved:
                return json.loads(saved)
            expected, phrase, blocks = rhythm.scheduled(pattern, ident)
            fingers = rhythm.finger_pair(pattern)
            single = rhythm.is_one_finger(pattern)
            pilot_count = len(pocket_one_finger.PILOT) if rhythm.has_one_finger_pilot(pattern) else 0
            clocked = not single and (pattern == "clocked" or phrase is not None or blocks is not None)
            is_quiet = pattern == "quiet"
            end = first + (rhythm.QUIET_MS if is_quiet else interval * (len(expected) - 1)) + rhythm.TAIL_MS
            if blocks:
                # Preserve the start of the 30-second test in the recorder's 32-second frame buffer.
                late = 1_800
            else:
                late = 7_000 if is_quiet else 14_000
            latest = end + late
            if not end <= signal.unix_ms() <= latest:
                raise ValueError("Die Rhythmusaufnahme ist noch nicht fertig oder zu lange her.")
            if is_quiet or blocks or end - (first - rhythm.LEAD_MS) > signal.MAX_MS + signal.PRE_MS + signal.POST_MS:
                span = signal.select_span(self.band.snapshot(), first - rhythm.LEAD_MS, end)
            else:
                span = signal.read_span(self.band, first - rhythm.LEAD_MS, end)
            signal.verify_signal(span.samples)
            paths = {"release": self.path / "pocket-tcn-sprint.npz", "peak": self.path / "pocket-peak-sprint.npz",
                     "meta_peak": self.path / "pocket-meta-peak-sprint.npz",
                     "direct": self.path / "pocket-direct-sprint.npz",
                     "direct_fit": self.path / "pocket-candidate-direct-sprint.npz",
                     "direct_aligned": self.path / "pocket-candidate-aligned-sprint.npz",
                     "direct_meta": self.path / "pocket-direct-meta-sprint.npz",
                     "direct_meta_personal": self.path / "pocket-direct-meta-personal-sprint.npz",
                     "direct_meta_transition": self.path / "pocket-direct-meta-transition-sprint.npz"}
            if fingers[1] == "ring":
                paths = {"direct_ring": self.path / "pocket-direct-index-ring.npz",
                         "direct_ring_fit": self.path / "pocket-candidate-index-ring.npz",
                         "direct_ring_foreign": self.path / "pocket-direct-index-ring-foreign.npz",
                         "direct_ring_foreign_fit": self.path / "pocket-candidate-index-ring-foreign.npz"}
            model_hashes = {}
            models = {}
            for name, path in paths.items():
                direct = name.startswith("direct")
                if (blocks and not direct) or not path.is_file():
                    continue
                load_model = EventWeights if direct else PocketModel
                if blocks or is_quiet or (single and name == "direct_meta_personal"):
                    artifact = path.read_bytes()
                    models[name] = load_model(BytesIO(artifact))
                    model_hashes[name] = sha256(artifact).hexdigest()
                else:
                    models[name] = load_model(path)
            if not blocks:
                for name in ("direct_meta", "direct_fit", "direct_meta_personal", "direct_meta_transition"):
                    if name in models:
                        models[name + "_125ms"] = models[name]
                if "direct_meta_personal" in models:
                    models["direct_meta_personal_switch"] = models["direct_meta_personal"]
            if not models:
                raise ValueError("Es fehlt ein Sprint-Modell für den Vergleich.")
            index_support = None
            support_path = self.path / "benchmark-model-index-and-wrist.npz"
            if (single or is_quiet) and "direct_meta_personal" in models and support_path.is_file():
                artifact = support_path.read_bytes()
                index_support = EventWeights(BytesIO(artifact))
                model_hashes["index_support"] = sha256(artifact).hexdigest()
            result = {"posture": posture, "pattern": pattern, "contacts_per_second": 1000 / interval,
                      "scores": rhythm.analyze(span, first, interval, expected, models, clocked=clocked,
                                               fingers=fingers, single=single, pilot_count=pilot_count,
                                               index_support=index_support)}
            if is_quiet:
                result.update(contacts_per_second=None, quiet_seconds=rhythm.QUIET_MS / 1000, model_hashes=model_hashes)
            elif clocked or single or pattern in ("transitions", "transitions-check"):
                result.update(contacts_per_second=None, beats_per_second=1000 / interval, phrase=phrase, fingers=list(fingers))
                if index_support is not None:
                    result["model_hashes"] = model_hashes
            if blocks:
                language = rhythm.text_language(pattern)
                seconds = (len(expected) - pilot_count) * interval / 1000
                pilot_seconds = pilot_count * interval / 1000
                result.update(phrases=[entry["text"] for entry in blocks], model_hashes=model_hashes,
                              expected_words=rhythm.text_words(pattern),
                              guided=pattern in rhythm.GUIDED_CLOCKED_TEXT,
                              pilot_seconds=pilot_seconds)
                for score in result["scores"].values():
                    primary = score["one_finger"] if single else score["clocked"]
                    score["text"] = rhythm.text_result(blocks, primary["candidates"], language, seconds)
                    if "confirmed" in primary:
                        score["text_confirmed"] = rhythm.text_result(blocks, primary["confirmed"]["candidates"], language, seconds)
                    calibrated = score.get("one_finger_pilot")
                    if calibrated is not None:
                        measured = rhythm.text_result(blocks, calibrated["candidates"], language, seconds)
                        measured["including_calibration_wpm"] = 60 * measured["correct_words"] / (seconds + pilot_seconds)
                        score["text_with_pilot"] = measured
                        if "confirmed" in calibrated:
                            confirmed = rhythm.text_result(blocks, calibrated["confirmed"]["candidates"], language, seconds)
                            confirmed["including_calibration_wpm"] = 60 * confirmed["correct_words"] / (seconds + pilot_seconds)
                            score["text_with_pilot_confirmed"] = confirmed
            db.execute("UPDATE rhythm_trials SET raw=?, report=? WHERE id=?",
                       (span.samples.astype("<u2").tobytes(), json.dumps(result, allow_nan=False), ident))
        return result

    def arm(self, sprint=False, candidate=False, detector="release"):
        if (detector not in ("release", "peak", "meta_peak", "direct", "direct_meta", "direct_meta_125ms",
                             "direct_meta_personal_125ms", "direct_meta_personal_switch", "direct_meta_transition_125ms")
                or (detector != "release" and not sprint)):
            raise ValueError("Die Spitzen-Erkennung ist für den Zwei-Finger-Modus verfügbar.")
        name = "pocket-candidate" if candidate else "pocket-tcn"
        if detector == "peak":
            name = "pocket-candidate-peak" if candidate else "pocket-peak"
        elif detector == "meta_peak":
            name = "pocket-meta-peak"
        elif detector == "direct":
            name = "pocket-candidate-direct" if candidate else "pocket-direct"
        elif detector in ("direct_meta", "direct_meta_125ms"):
            name = "pocket-direct-meta"
        elif detector in ("direct_meta_personal_125ms", "direct_meta_personal_switch"):
            name = "pocket-direct-meta-personal"
        elif detector == "direct_meta_transition_125ms":
            name = "pocket-direct-meta-transition"
        model_path = self.path / (name + ("-sprint.npz" if sprint else ".npz"))
        if not model_path.is_file():
            raise ValueError("Für die Bandübung fehlt das Pocket-Modell.")
        quiet_now = signal.unix_ms()
        quiet = signal.read_span(self.band, quiet_now - 1150, quiet_now - 120)
        snapshot = self.band.snapshot()
        if not snapshot or quiet_now - snapshot[-1][2] > 1700:
            raise ValueError("Das Band liefert gerade keine Rohdaten.")
        with self.lock:
            mtime = model_path.stat().st_mtime_ns
            previous = self.models.get(model_path)
            if previous is None or previous[0] != mtime:
                loader = EventWeights if detector.startswith("direct") else PocketModel
                artifact = model_path.read_bytes()
                self.models[model_path] = (mtime, loader(BytesIO(artifact)), sha256(artifact).hexdigest())
            ident = uuid4().hex
            gap = same = None
            if detector.startswith("direct"):
                gap, same = contact_gaps(detector)
                gate = EventGate(quiet.samples, self.models[model_path][1], DIRECT_THRESHOLD, DIRECT_MARGIN,
                                 minimum_gap=gap, same_finger_gap=same)
            elif detector == "release":
                gate = ContactGate(quiet.samples, fit_window)
            else:
                gate = PeakGate(quiet.samples, CONSERVATIVE_THRESHOLD)
            self.live = {"id": ident, "tail": snapshot[-1][:2], "pending": [],
                         "gate": gate, "model": self.models[model_path][1], "detector": detector, "sprint": sprint,
                         "filter_gap_blocks": gap, "filter_same_finger_blocks": same,
                         "model_name": model_path.name, "model_hash": self.models[model_path][2]}
            return {"id": ident, "detector": detector}

    def stop(self, ident):
        with self.lock:
            if self.live is not None and ident == self.live["id"]:
                self.live = None
        return {"stopped": True}

    def read(self, ident):
        with self.lock:
            task = self.live
            if task is None or task["id"] != ident:
                raise ValueError("Starte die Bandübung erneut.")
            frames = self.band.snapshot()
            if not frames or signal.unix_ms() - frames[-1][2] > 1700:
                self.live = None
                raise ValueError("Das Live-Signal wurde unterbrochen.")
            last = next((i for i in range(len(frames) - 1, -1, -1) if frames[i][:2] == task["tail"]), None)
            if last is None:
                self.live = None
                raise ValueError("Der Banddatenstrom ist neu gestartet.")
            results = []
            skipped = False
            new_frames = frames[last + 1:]
            for frame in new_frames:
                if (frame[0] != task["tail"][0] + 1
                        or abs(frame[1] - task["tail"][1] - FRAME_SAMPLES * PERIOD_US) > 2500):
                    task["gate"].clear()
                    task["pending"].clear()
                    results.clear()
                    skipped = True
                task["tail"] = frame[:2]
                task["pending"].extend(frame[3])
                if len(task["pending"]) < signal.HOP:
                    continue
                block = np.asarray(task["pending"], dtype=np.uint16)
                task["pending"].clear()
                raw = task["gate"].push(block)
                if raw is not None:
                    if task["detector"].startswith("direct"):
                        outcome = raw
                    elif task["detector"] != "release":
                        _, windows = raw
                        outcome = task["model"].classify_windows(windows)
                    else:
                        outcome = task["model"].classify(raw)
                    if outcome["label"] != "rest":
                        results.append({**outcome, "stamp": frame[2]})
            evidence = task.get("challenge")
            if evidence is not None:
                evidence["frames"] += sum(frame[2] >= evidence["started"] for frame in new_frames)
                if skipped:
                    evidence["events"].append({"label": "gap"})
                evidence["events"].extend(event for event in results if event["stamp"] >= evidence["started"])
            return {"events": results, "gap": skipped}
