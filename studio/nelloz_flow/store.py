"""Local word recordings, prompt cursor and training/test provenance."""

from contextlib import contextmanager
import hashlib
import json
import secrets
import sqlite3
import zlib
from uuid import uuid4

import numpy as np

from . import corpus as external_corpus, prompts
from .signal import BAND_HZ, unix_ms


SCHEMA = """
CREATE TABLE IF NOT EXISTS phones (
    id TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, expires_ms INTEGER NOT NULL,
    seen_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, mode TEXT NOT NULL,
    role TEXT NOT NULL, position INTEGER NOT NULL DEFAULT 0, created_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS takes (
    id TEXT PRIMARY KEY, session TEXT NOT NULL REFERENCES sessions(id),
    position INTEGER NOT NULL, role TEXT NOT NULL, mode TEXT NOT NULL, word TEXT NOT NULL,
    spelling TEXT NOT NULL, start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
    rate INTEGER NOT NULL, samples BLOB NOT NULL, trace TEXT NOT NULL,
    clock_error REAL NOT NULL, saved_ms INTEGER NOT NULL,
    UNIQUE (session, position)
);
CREATE INDEX IF NOT EXISTS takes_role ON takes(role, saved_ms);
CREATE INDEX IF NOT EXISTS takes_time ON takes(start_ms, end_ms);
CREATE TABLE IF NOT EXISTS sentences (text TEXT PRIMARY KEY, saved_ms INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS shown_prompts (
    session TEXT NOT NULL REFERENCES sessions(id), block INTEGER NOT NULL,
    slot INTEGER NOT NULL, normalized TEXT NOT NULL UNIQUE,
    sentence TEXT NOT NULL, source_id TEXT NOT NULL, author TEXT NOT NULL,
    PRIMARY KEY (session, block, slot)
);
"""


class Store:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")
            if "plan_version" not in {row["name"] for row in db.execute("PRAGMA table_info(sessions)")}:
                db.execute("ALTER TABLE sessions ADD COLUMN plan_version INTEGER NOT NULL DEFAULT 0")

    @contextmanager
    def connect(self):
        connection = sqlite3.connect(self.path, timeout=8)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def register_phone(self, token):
        phone = uuid4().hex
        now = unix_ms()
        with self.connect() as db:
            db.execute("DELETE FROM phones WHERE expires_ms < ?", (now,))
            db.execute("INSERT INTO phones VALUES(?,?,?,?)",
                       (phone, hashlib.sha256(token.encode()).hexdigest(), now + 24 * 3600000, now))
        return phone

    def phone_owner(self, token, touch=False):
        hashed = hashlib.sha256(token.encode()).hexdigest()
        now = unix_ms()
        with self.connect() as db:
            row = db.execute("SELECT id, seen_ms FROM phones WHERE digest=? AND expires_ms>?",
                             (hashed, now)).fetchone()
            if row and touch and now - row["seen_ms"] > 5000:
                db.execute("UPDATE phones SET seen_ms=? WHERE id=?", (now, row["id"]))
        return row["id"] if row else None

    def active_phones(self):
        now = unix_ms()
        with self.connect() as db:
            return db.execute("SELECT count(*) FROM phones WHERE expires_ms>? AND seen_ms>?",
                              (now, now - 45000)).fetchone()[0]

    def disconnect_phones(self):
        with self.connect() as db:
            db.execute("DELETE FROM phones")

    def state(self, session, owner):
        with self.connect() as db:
            return self._target(db, session, owner)

    def new_session(self, owner, mode, role):
        prompts.prompts(mode, role)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT id FROM sessions WHERE owner=? AND mode=? AND role=? AND plan_version=? ORDER BY created_ms DESC LIMIT 1",
                                  (owner, mode, role, prompts.ANCHOR_PLAN)).fetchone()
            if existing:
                return self._target(db, existing["id"], owner)
            session = uuid4().hex
            db.execute("INSERT INTO sessions(id,owner,mode,role,created_ms,plan_version) VALUES(?,?,?,?,?,?)",
                       (session, owner, mode, role, unix_ms(), prompts.ANCHOR_PLAN))
            return self._target(db, session, owner)

    def _external_sentences(self, db, row):
        language = "en" if row["mode"].startswith(("lex-en", "morse-en")) else "de"
        pool = external_corpus.sentences(language, row["role"])
        block = row["position"] // 20
        args = row["id"], block
        saved = db.execute("SELECT * FROM shown_prompts WHERE session=? AND block=? ORDER BY slot", args).fetchall()
        if len(saved) == 2:
            return saved
        while pool and len(saved) < 2:
            start = secrets.randbelow(len(pool))
            for offset in range(len(pool)):
                entry = pool[(start + offset) % len(pool)]
                inserted = db.execute("INSERT OR IGNORE INTO shown_prompts VALUES(?,?,?,?,?,?,?)",
                                      (*args, len(saved), *entry))
                if inserted.rowcount:
                    saved = db.execute("SELECT * FROM shown_prompts WHERE session=? AND block=? ORDER BY slot", args).fetchall()
                    break
            else:
                break
        if len(saved) == 2:
            return saved
        raise ValueError("Keine unbenutzten Sätze aus dem lokalen Tatoeba-Datensatz verfügbar.")

    def _target(self, db, session, owner):
        row = db.execute("SELECT * FROM sessions WHERE id=? AND owner=?", (session, owner)).fetchone()
        if not row:
            raise ValueError("Diese Aufnahmerunde ist nicht verfügbar. Starte eine neue Runde.")
        if row["plan_version"] == 1:
            raise ValueError("Die Eingaben wurden auf Kürzel umgestellt. Lade die Seite für eine neue Runde neu.")
        external = []
        if row["plan_version"] >= 4 and row["mode"] not in prompts.WORD_MODES:
            external = self._external_sentences(db, row)
        if row["plan_version"]:
            corpus = prompts.random_prompts(row["mode"], row["role"], row["position"], session, row["plan_version"],
                                            tuple(entry["sentence"] for entry in external))
        else:
            corpus = prompts.prompts(row["mode"], row["role"], row["position"])
        columns = [(i, j, sentence, parts, word)
                   for i, sentence in enumerate(corpus)
                   for parts in (prompts.words(sentence),)
                   for j, word in enumerate(parts)]
        line, index, sentence, parts, word = columns[row["position"] % len(columns)]
        source = next(({"id": entry["source_id"], "author": entry["author"]}
                       for entry in external if entry["sentence"] == sentence), None)
        morse = row["mode"] in prompts.MORSE_MODES
        recorded = row["position"] if morse else db.execute(
            "SELECT count(*) FROM takes WHERE session=?", (session,)).fetchone()[0]
        return {"session": session, "mode": row["mode"], "role": row["role"], "position": row["position"],
                "round": row["position"] // len(columns) + 1, "line": line + 1, "lines": len(corpus),
                "anchor": prompts.ANCHOR if not morse and row["plan_version"] >= prompts.ANCHOR_PLAN else None,
                "sentence": sentence, "words": parts, "word_index": index, "word": word, "source": source,
                "spelling": (word if morse else prompts.abbreviation(word) if row["plan_version"] >= 2 else
                             prompts.SHORTHAND.get(word, word)
                             if not row["plan_version"] and row["mode"] in ("short", "air-short")
                             else prompts.spelling(word, row["mode"])), "recorded": recorded}

    def advance_morse(self, session, owner, position, language):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self._target(db, session, owner)
            if not current["mode"].startswith(f"morse-{language}-"):
                raise ValueError("Keine Morse-Runde ausgewählt.")
            if current["position"] == position:
                db.execute("UPDATE sessions SET position=position+1 WHERE id=?", (session,))
                return self._target(db, session, owner)
            return current

    def already_saved(self, take, session, owner):
        with self.connect() as db:
            hit = db.execute("SELECT 1 FROM takes JOIN sessions ON sessions.id=takes.session "
                             "WHERE takes.id=? AND takes.session=? AND sessions.owner=?",
                             (take, session, owner)).fetchone()
            return self._target(db, session, owner) if hit else None

    def save_word(self, take, owner, target, span, trace, clock_error):
        span_end = span.start_ms + round(len(span.samples) * 1000 / BAND_HZ)
        data = zlib.compress(np.asarray(span.samples, dtype="<u2").tobytes(), level=3)
        session = target["session"]
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT 1 FROM takes WHERE id=? AND session=?", (take, session)).fetchone()
            current = self._target(db, session, owner)
            if existing:
                return current, False
            if current["position"] != target["position"]:
                raise ValueError("Diese Aufgabe hat sich geändert. Lade die aktuelle Aufgabe.")
            # Words in a quick sentence may share padding, but their recorded movement may not.
            previous = db.execute("SELECT max(end_ms) FROM takes WHERE session=?", (session,)).fetchone()[0]
            if previous is not None and span.start_ms < previous - 35:
                raise ValueError("Beginne das nächste Wort erst, wenn das vorige gespeichert ist.")
            overlap = db.execute("SELECT 1 FROM takes WHERE start_ms < ? AND end_ms > ? "
                                 "AND role != ? LIMIT 1", (span_end - 35, span.start_ms + 35, current["role"])).fetchone()
            if overlap:
                raise ValueError("Das Fenster überschneidet eine getrennte Trainings- oder Testaufnahme.")
            db.execute("INSERT INTO takes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (take, session, current["position"], current["role"], current["mode"],
                        current["word"], current["spelling"], span.start_ms, span_end, BAND_HZ, data,
                        json.dumps(trace, separators=(",", ":")), clock_error, unix_ms()))
            db.execute("UPDATE sessions SET position=position+1 WHERE id=?", (session,))
            return self._target(db, session, owner), True

    def summary(self, anchor_only=False):
        source = "FROM takes"
        params = ()
        if anchor_only:
            source += " JOIN sessions ON sessions.id=takes.session WHERE plan_version=?"
            params = (prompts.ANCHOR_PLAN,)
        training = source + (" AND" if anchor_only else " WHERE") + " takes.role='train'"
        with self.connect() as db:
            roles = {row["role"]: row["total"] for row in
                     db.execute("SELECT takes.role, count(*) AS total " + source + " GROUP BY takes.role", params)}
            modes = {row["mode"]: row["total"] for row in
                     db.execute("SELECT takes.mode, count(*) AS total " + source + " GROUP BY takes.mode", params)}
            labels = {row["word"]: row["total"] for row in
                      db.execute("SELECT word, count(*) AS total " + training + " GROUP BY word", params)}
        return {"train": roles.get("train", 0), "test": roles.get("test", 0),
                "labels": labels, "modes": modes}

    def read_takes(self, role, anchor_only=False):
        with self.connect() as db:
            query = "SELECT word, spelling, takes.mode, session, rate, samples FROM takes"
            if anchor_only:
                query += " JOIN sessions ON sessions.id=takes.session WHERE takes.role=? AND plan_version=?"
                args = (role, prompts.ANCHOR_PLAN)
            else:
                query += " WHERE role=?"
                args = (role,)
            for row in db.execute(query + " ORDER BY saved_ms, takes.id", args):
                raw = np.frombuffer(zlib.decompress(row["samples"]), dtype="<u2").reshape(-1, 8)
                yield row, raw

    def remember(self, text):
        with self.connect() as db:
            db.execute("INSERT OR REPLACE INTO sentences VALUES(?,?)", (text, unix_ms()))

    def written_sentences(self):
        with self.connect() as db:
            return [row["text"] for row in db.execute("SELECT text FROM sentences ORDER BY saved_ms DESC LIMIT 2000")]
