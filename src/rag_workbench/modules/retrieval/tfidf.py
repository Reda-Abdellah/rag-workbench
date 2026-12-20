import math
import re
from collections import Counter

from rag_workbench.core.interfaces import DocumentStore, Retriever
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk


def _tok(t):
    return re.findall(r"[a-z0-9]+", t.lower())


@register("retriever", "tfidf")
class TFIDFRetriever(Retriever):
    def __init__(self, document_store: DocumentStore):
        self.store = document_store

    def retrieve(self, query, top_k=10):
        chunks = self.store.get_all()
        if not chunks:
            return []
        corpus = [_tok(c.content) for c in chunks]
        N = len(corpus)
        df = Counter(t for doc in corpus for t in set(doc))
        q_terms = _tok(query)
        scores = []
        for chunk, doc in zip(chunks, corpus):
            tf = Counter(doc)
            dl = len(doc) or 1
            score = sum((tf[t] / dl) * math.log((N + 1) / (df.get(t, 0) + 1)) for t in q_terms)
            scores.append((chunk, score))
        scores.sort(key=lambda x: -x[1])
        return [
            RetrievedChunk(
                id=c.id,
                content=c.content,
                metadata=dict(c.metadata),
                source=c.source,
                parent_id=c.parent_id,
                chunk_index=c.chunk_index,
                score=s,
                retrieval_method="tfidf",
            )
            for c, s in scores[:top_k]
            if s > 0
        ]
