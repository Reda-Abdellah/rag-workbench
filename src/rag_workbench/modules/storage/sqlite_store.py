import json
import sqlite3
from pathlib import Path

from rag_workbench.core.interfaces import DocumentStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk


@register("document_store", "sqlite")
class SQLiteDocumentStore(DocumentStore):
    def __init__(self, path: str = "rag_store.db"):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.path)

    def _init_db(self):
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, content TEXT, metadata TEXT, source TEXT, parent_id TEXT, chunk_index INTEGER)"
            )

    def upsert(self, chunks):
        with self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO chunks VALUES(?,?,?,?,?,?)",
                [
                    (
                        ch.id,
                        ch.content,
                        json.dumps(ch.metadata),
                        ch.source,
                        ch.parent_id,
                        ch.chunk_index,
                    )
                    for ch in chunks
                ],
            )

    def get(self, ids):
        if not ids:
            return []
        with self._conn() as c:
            ph = ",".join("?" * len(ids))
            return [
                self._r(r)
                for r in c.execute(f"SELECT * FROM chunks WHERE id IN ({ph})", ids).fetchall()
            ]

    def get_all(self):
        with self._conn() as c:
            return [self._r(r) for r in c.execute("SELECT * FROM chunks").fetchall()]

    def delete(self, ids):
        with self._conn() as c:
            c.executemany("DELETE FROM chunks WHERE id=?", [(i,) for i in ids])

    def exists(self, id):
        with self._conn() as c:
            return c.execute("SELECT 1 FROM chunks WHERE id=?", (id,)).fetchone() is not None

    @staticmethod
    def _r(r):
        return Chunk(
            id=r[0],
            content=r[1],
            metadata=json.loads(r[2]),
            source=r[3],
            parent_id=r[4],
            chunk_index=r[5] or 0,
        )
