from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path


class IncrementalIndexer:
    def __init__(self, state_path: str = ".rag/index_state.db"):
        self.state_path = state_path
        Path(state_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.state_path)

    def _init_db(self):
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS source_state (source TEXT PRIMARY KEY, content_hash TEXT NOT NULL, mtime REAL, chunk_ids TEXT NOT NULL)"
            )

    @staticmethod
    def _hash(content):
        return hashlib.sha256(content.encode()).hexdigest()

    def get_state(self, source):
        with self._conn() as c:
            row = c.execute(
                "SELECT content_hash,mtime,chunk_ids FROM source_state WHERE source=?", (source,)
            ).fetchone()
        if not row:
            return None
        return {"content_hash": row[0], "mtime": row[1], "chunk_ids": json.loads(row[2])}

    def is_unchanged(self, source, content, mtime=None):
        state = self.get_state(source)
        if not state:
            return False
        if mtime is not None and mtime != state.get("mtime"):
            return False
        return self._hash(content) == state["content_hash"]

    def get_stale_chunk_ids(self, source):
        state = self.get_state(source)
        return state["chunk_ids"] if state else []

    def commit(self, source, content, chunks, mtime=None):
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO source_state VALUES (?,?,?,?)",
                (source, self._hash(content), mtime, json.dumps([ch.id for ch in chunks])),
            )

    def remove(self, source):
        with self._conn() as c:
            c.execute("DELETE FROM source_state WHERE source=?", (source,))

    def all_sources(self):
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT source FROM source_state").fetchall()]
