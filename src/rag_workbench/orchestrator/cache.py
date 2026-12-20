from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path

from rag_workbench.core.types import GenerationResult, RetrievedChunk


class QueryCache:
    def __init__(
        self, pipeline_id: str = "default", cache_path: str = ".rag/query_cache.db", ttl: int = 3600
    ):
        self.pipeline_id = pipeline_id
        self.cache_path = cache_path
        self.ttl = ttl
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.cache_path)

    def _init_db(self):
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS query_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, created_at REAL NOT NULL)"
            )

    def _key(self, query):
        return hashlib.sha256(f"{self.pipeline_id}:{query}".encode()).hexdigest()

    def get(self, query):
        with self._conn() as c:
            row = c.execute(
                "SELECT value,created_at FROM query_cache WHERE key=?", (self._key(query),)
            ).fetchone()
        if not row:
            return None
        if time.time() - row[1] > self.ttl:
            self.invalidate(query)
            return None
        try:
            d = json.loads(row[0])
            sources = [RetrievedChunk(**s) for s in d.get("sources", [])]
            return GenerationResult(
                answer=d["answer"],
                sources=sources,
                verified=d.get("verified", False),
                faithfulness_score=d.get("faithfulness_score"),
                metadata=d.get("metadata", {}),
            )
        except Exception:
            return None

    def set(self, query, result):
        value = json.dumps(
            {
                "answer": result.answer,
                "sources": [
                    {
                        "id": s.id,
                        "content": s.content,
                        "metadata": s.metadata,
                        "source": s.source,
                        "parent_id": s.parent_id,
                        "chunk_index": s.chunk_index,
                        "score": s.score,
                        "retrieval_method": s.retrieval_method,
                    }
                    for s in result.sources
                ],
                "verified": result.verified,
                "faithfulness_score": result.faithfulness_score,
                "metadata": result.metadata,
            }
        )
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO query_cache VALUES (?,?,?)",
                (self._key(query), value, time.time()),
            )

    def invalidate(self, query):
        with self._conn() as c:
            c.execute("DELETE FROM query_cache WHERE key=?", (self._key(query),))

    def clear(self):
        with self._conn() as c:
            c.execute("DELETE FROM query_cache")

    def stats(self):
        with self._conn() as c:
            total = c.execute("SELECT COUNT(*) FROM query_cache").fetchone()[0]
            fresh = c.execute(
                "SELECT COUNT(*) FROM query_cache WHERE created_at>?", (time.time() - self.ttl,)
            ).fetchone()[0]
        return {"total_entries": total, "fresh_entries": fresh, "ttl": self.ttl}
