"""Local SQLite conversation storage. No model credentials or tool state stored."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import uuid


class SessionStore:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            with db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE IF NOT EXISTS turns (
                        session_id TEXT NOT NULL REFERENCES sessions(id),
                        ordinal INTEGER NOT NULL,
                        request_id TEXT NOT NULL UNIQUE,
                        query TEXT NOT NULL,
                        status TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        values_json TEXT NOT NULL,
                        citations_json TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY(session_id, ordinal)
                    );
                """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def create(self):
        ident = uuid.uuid4().hex
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO sessions(id) VALUES (?)", (ident,))
        return ident

    def exists(self, ident):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM sessions WHERE id=?", (ident,)).fetchone() is not None

    def append(self, ident, request_id, query, result):
        if result.status not in ("ok", "insufficient_data"):
            raise ValueError("Only completed conversational turns can be stored")
        # One transaction assigns the sequence and saves the full turn atomically.
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            ordinal = db.execute(
                "SELECT COALESCE(MAX(ordinal), 0)+1 FROM turns WHERE session_id=?",
                (ident,)).fetchone()[0]
            db.execute("""INSERT INTO turns(session_id, ordinal, request_id, query,
                status, answer, values_json, citations_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (ident, ordinal, request_id, query, result.status, result.answer,
                 json.dumps(result.values, ensure_ascii=False),
                 json.dumps(result.citations, ensure_ascii=False)))
        return ordinal

    def read(self, ident, limit=20):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT ordinal, request_id, query, status, answer,
                values_json, citations_json, created_at FROM turns WHERE session_id=?
                ORDER BY ordinal DESC LIMIT ?""", (ident, limit)).fetchall()
        result = []
        for row in reversed(rows):
            turn = dict(row)
            turn["values"] = json.loads(turn.pop("values_json"))
            turn["citations"] = json.loads(turn.pop("citations_json"))
            result.append(turn)
        return result

    def history(self, ident, max_turns=4, max_chars=6000):
        # Select a contiguous recent suffix of whole user/assistant pairs.
        # Char budget is an approximate context bound, not a token count.
        pairs = []
        used = 0
        for turn in reversed(self.read(ident, max_turns)):
            assistant = json.dumps({
                "status": turn["status"], "answer": turn["answer"][:1800],
                "values": turn["values"], "citations": turn["citations"],
            }, ensure_ascii=False)
            cost = len(turn["query"]) + len(assistant)
            if used + cost > max_chars:
                break
            pairs.append([{"role": "user", "content": turn["query"]},
                          {"role": "assistant", "content": assistant}])
            used += cost
        return [message for pair in reversed(pairs) for message in pair]
