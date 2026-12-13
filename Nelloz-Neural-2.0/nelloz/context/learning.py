from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import time
import uuid

from .datasets import write_jsonl
from .schema import Action, Sample, normalize_context, normalize_gesture


class LearningStore:
    """Local only. The runtime opens this database only after an explicit flag."""
    def __init__(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(p, timeout=1.5)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("""CREATE TABLE IF NOT EXISTS reviews (
            id TEXT PRIMARY KEY, session TEXT NOT NULL, time REAL NOT NULL, app TEXT NOT NULL,
            context TEXT NOT NULL, gesture TEXT NOT NULL, prediction TEXT NOT NULL,
            confidence REAL NOT NULL, margin REAL NOT NULL, label TEXT, quality TEXT
        )""")
        self.session = uuid.uuid4().hex
        self.started = time.monotonic()

    def append(self, snapshot, gesture, prediction):
        if snapshot.context.password is not False or gesture.source != "real_band":
            return None
        identity = uuid.uuid4().hex
        with self.connection:
            self.connection.execute("INSERT INTO reviews VALUES(?,?,?,?,?,?,?,?,?,?,?)", (
                identity, self.session, time.monotonic() - self.started, snapshot.app_id,
                json.dumps(asdict(snapshot.context), allow_nan=False),
                json.dumps(asdict(gesture), allow_nan=False),
                prediction.action.value, prediction.confidence, prediction.margin, None, None))
        return identity

    def review(self, count=20, *, pending=True):
        where = "WHERE label IS NULL" if pending else ""
        fields = "id, prediction, confidence, margin, label, quality"
        return self.connection.execute(f"SELECT {fields} FROM reviews {where} ORDER BY margin ASC, rowid DESC LIMIT ?",
                                       (max(1, min(count, 1000)),)).fetchall()

    def label(self, identity, action):
        action = Action(action).value
        with self.connection:
            result = self.connection.execute(
                "UPDATE reviews SET label=?, quality=CASE WHEN prediction=? THEN 'confirmed' ELSE 'corrected' END WHERE id=?",
                (action, action, identity))
        return result.rowcount == 1

    def details(self, identity):
        row = self.connection.execute("SELECT context, gesture FROM reviews WHERE id=?", (identity,)).fetchone()
        if row is None:
            return None
        return {"context": json.loads(row[0]), "gesture": json.loads(row[1])}

    def samples(self):
        for session, stamp, app, context, gesture, label, quality in self.connection.execute(
                "SELECT session, time, app, context, gesture, label, quality FROM reviews WHERE label IS NOT NULL"):
            yield Sample(normalize_context(json.loads(context)), normalize_gesture(json.loads(gesture)),
                         Action(label), session, "personal", quality, stamp, app_id=app)

    def export(self, path):
        write_jsonl(path, self.samples())

    def close(self):
        self.connection.close()
