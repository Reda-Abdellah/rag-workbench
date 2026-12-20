from __future__ import annotations

import numpy as np

from rag_workbench.core.interfaces import VectorStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, RetrievedChunk


@register("vector_store", "cosine")
class InMemoryCosineVectorStore(VectorStore):
    """Exact cosine search in memory, vectorised with NumPy.

    Vectors are L2-normalised once and stacked into a matrix that is rebuilt lazily
    after writes, so a query is one matrix-vector product plus a partial sort.
    """

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None

    def upsert(self, chunks):
        for c in chunks:
            if c.embedding:
                self._chunks[c.id] = c
        self._matrix = None

    def delete(self, ids):
        for i in ids:
            self._chunks.pop(i, None)
        self._matrix = None

    def _index(self) -> np.ndarray:
        if self._matrix is None:
            self._ids = list(self._chunks)
            if self._ids:
                m = np.asarray([self._chunks[i].embedding for i in self._ids], dtype=np.float32)
                norms = np.linalg.norm(m, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._matrix = m / norms
            else:
                self._matrix = np.empty((0, 0), dtype=np.float32)
        return self._matrix

    def search(self, vector, top_k=10):
        matrix = self._index()
        if not self._ids or top_k <= 0:
            return []
        q = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(q))
        scores = matrix @ (q / norm) if norm else np.zeros(len(self._ids), dtype=np.float32)
        k = min(top_k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]  # score desc, then insertion order
        results = []
        for j in top:
            c = self._chunks[self._ids[j]]
            results.append(
                RetrievedChunk(
                    id=c.id,
                    content=c.content,
                    metadata=dict(c.metadata),
                    source=c.source,
                    parent_id=c.parent_id,
                    chunk_index=c.chunk_index,
                    embedding=c.embedding,
                    score=float(scores[j]),
                    retrieval_method="cosine",
                )
            )
        return results
