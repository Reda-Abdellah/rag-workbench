import math
import re
from collections import Counter, defaultdict

from rag_workbench.core.interfaces import DocumentStore, Retriever
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk

# \w is Unicode-aware: "données" stays one token instead of "donn" + "es".
_TOKEN = re.compile(r"\w+")


def _tok(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@register("retriever", "bm25")
class BM25Retriever(Retriever):
    """Okapi BM25 over the document store.

    The inverted index is built once and reused until the store's contents change,
    so a query only touches the postings of its own terms instead of re-tokenising
    the whole corpus.
    """

    def __init__(self, document_store: DocumentStore, k1: float = 1.5, b: float = 0.75):
        self.store = document_store
        self.k1 = k1
        self.b = b
        self._signature: tuple[int, int] | None = None
        self._chunks: list = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._doc_len: list[int] = []
        self._avgdl = 0.0

    def _ensure_index(self) -> None:
        chunks = self.store.get_all()
        signature = (len(chunks), hash(tuple((c.id, c.content) for c in chunks)))
        if signature == self._signature:
            return
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        doc_len = []
        for i, chunk in enumerate(chunks):
            tokens = _tok(chunk.content)
            doc_len.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term].append((i, tf))
        self._chunks = chunks
        self._postings = dict(postings)
        self._doc_len = doc_len
        self._avgdl = (sum(doc_len) / len(doc_len)) if doc_len else 0.0
        self._signature = signature

    def retrieve(self, query, top_k=10):
        self._ensure_index()
        if not self._chunks or self._avgdl == 0:
            return []
        n_docs = len(self._chunks)
        scores: dict[int, float] = defaultdict(float)
        for term in _tok(query):
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1)
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self._doc_len[i] / self._avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        results = []
        for i, score in ranked:
            if score <= 0:
                continue
            c = self._chunks[i]
            results.append(
                RetrievedChunk(
                    id=c.id,
                    content=c.content,
                    metadata=dict(c.metadata),
                    source=c.source,
                    parent_id=c.parent_id,
                    chunk_index=c.chunk_index,
                    score=score,
                    retrieval_method="bm25",
                )
            )
        return results
