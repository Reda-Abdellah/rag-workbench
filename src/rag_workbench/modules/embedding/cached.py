from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path

from rag_workbench.core.interfaces import Embedder
from rag_workbench.core.registry import register


@register("embedder", "cached")
class CachedEmbedder(Embedder):
    def __init__(self, inner: Embedder, cache_path: str = ".embedding_cache.db"):
        self.inner = inner
        self.cache_path = cache_path
        if cache_path != ":memory:":
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.cache_path)

    def _init_db(self):
        with self._conn() as c:
            c.execute(
                "CREATE TABLE IF NOT EXISTS cache (text_hash TEXT PRIMARY KEY, vector TEXT NOT NULL)"
            )

    @staticmethod
    def _hash(text):
        return hashlib.sha256(text.encode()).hexdigest()

    def embed(self, texts):
        hashes = [self._hash(t) for t in texts]
        cached = {}
        with self._conn() as c:
            for h in hashes:
                row = c.execute("SELECT vector FROM cache WHERE text_hash=?", (h,)).fetchone()
                if row:
                    cached[h] = json.loads(row[0])
        misses = [(i, t) for i, (t, h) in enumerate(zip(texts, hashes)) if h not in cached]
        if misses:
            new_vecs = self.inner.embed([t for _, t in misses])
            with self._conn() as c:
                for (i, _t), vec in zip(misses, new_vecs, strict=True):
                    h = hashes[i]
                    c.execute("INSERT OR REPLACE INTO cache VALUES (?,?)", (h, json.dumps(vec)))
                    cached[h] = vec
        return [cached[h] for h in hashes]

    def embed_query(self, text):
        return self.inner.embed_query(text)

    def cache_stats(self):
        with self._conn() as c:
            count = c.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        return {"cached_entries": count}
