"""Regression tests for the retrieval fixes: Unicode BM25, cached BM25 index,
vectorised cosine search and query/passage prompts for asymmetric embedders."""

import math

import pytest

from rag_workbench.core.interfaces import Embedder
from rag_workbench.core.types import Chunk
from rag_workbench.modules.embedding.cached import CachedEmbedder
from rag_workbench.modules.embedding.sentence_transformer import SentenceTransformerEmbedder
from rag_workbench.modules.retrieval.bm25 import BM25Retriever
from rag_workbench.modules.retrieval.dense import DenseRetriever
from rag_workbench.modules.storage.cosine import InMemoryCosineVectorStore
from rag_workbench.modules.storage.memory import InMemoryDocumentStore


def _store(*texts):
    store = InMemoryDocumentStore()
    store.upsert([Chunk(id=f"c{i}", content=t) for i, t in enumerate(texts)])
    return store


def test_bm25_keeps_accented_words_whole():
    store = _store("les données patients sont chiffrées", "rapport financier annuel")
    results = BM25Retriever(store).retrieve("données", top_k=5)
    assert [r.id for r in results] == ["c0"]


def test_bm25_index_is_reused_then_rebuilt_after_writes():
    store = _store("alpha beta", "gamma delta")
    retriever = BM25Retriever(store)
    retriever.retrieve("alpha")
    signature = retriever._signature
    retriever.retrieve("gamma")
    assert retriever._signature == signature  # no rebuild between queries

    store.upsert([Chunk(id="c9", content="epsilon zeta")])
    assert [r.id for r in retriever.retrieve("epsilon")] == ["c9"]
    assert retriever._signature != signature


def test_bm25_matches_reference_formula():
    store = _store("apple apple banana", "banana cherry", "cherry date date date")
    k1, b = 1.5, 0.75
    docs = [d.content.split() for d in store.get_all()]
    avgdl = sum(map(len, docs)) / len(docs)

    def ref(doc, terms):
        n = len(docs)
        total = 0.0
        for t in terms:
            if t not in doc:
                continue
            df = sum(t in d for d in docs)
            tf = doc.count(t)
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
            total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / avgdl))
        return total

    results = BM25Retriever(store, k1=k1, b=b).retrieve("banana cherry", top_k=3)
    by_id = {r.id: r.score for r in results}
    for i, doc in enumerate(docs):
        expected = ref(doc, ["banana", "cherry"])
        if expected > 0:
            assert by_id[f"c{i}"] == pytest.approx(expected)


def test_cosine_search_matches_brute_force_and_handles_deletes():
    vectors = {
        "a": [1.0, 0.0, 0.0],
        "b": [0.6, 0.8, 0.0],
        "c": [0.0, 0.0, 2.0],
        "d": [0.9, 0.1, 0.0],
    }
    store = InMemoryCosineVectorStore()
    store.upsert([Chunk(id=k, content=k, embedding=v) for k, v in vectors.items()])
    query = [1.0, 0.2, 0.0]

    def cos(u, v):
        return sum(x * y for x, y in zip(u, v)) / (
            math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v))
        )

    expected = sorted(vectors, key=lambda k: -cos(query, vectors[k]))
    results = store.search(query, top_k=4)
    assert [r.id for r in results] == expected
    assert results[0].score == pytest.approx(cos(query, vectors[expected[0]]), abs=1e-6)

    store.delete([expected[0]])
    assert expected[0] not in [r.id for r in store.search(query, top_k=4)]
    assert InMemoryCosineVectorStore().search(query, top_k=3) == []


class _RecordingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        import numpy as np

        self.calls.append(list(texts))
        return np.ones((len(texts), 3), dtype=np.float32)


def test_sentence_transformer_applies_query_and_passage_prefixes():
    emb = SentenceTransformerEmbedder("any", query_prefix="query: ", passage_prefix="passage: ")
    emb._model = _RecordingModel()
    emb.embed(["doc one"])
    emb.embed_query("what is x")
    assert emb._model.calls == [["passage: doc one"], ["query: what is x"]]


class _QueryAwareEmbedder(Embedder):
    def embed(self, texts):
        return [[0.0, 1.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


def test_dense_retriever_uses_the_query_embedding(tmp_path):
    store = InMemoryCosineVectorStore()
    store.upsert(
        [
            Chunk(id="query-like", content="x", embedding=[1.0, 0.0]),
            Chunk(id="passage-like", content="y", embedding=[0.0, 1.0]),
        ]
    )
    assert DenseRetriever(_QueryAwareEmbedder(), store).retrieve("q", top_k=1)[0].id == "query-like"

    cached = CachedEmbedder(_QueryAwareEmbedder(), cache_path=str(tmp_path / "cache.db"))
    assert cached.embed_query("q") == [1.0, 0.0]


def test_sqlite_stores_create_missing_parent_directories(tmp_path):
    from rag_workbench.modules.storage.sqlite_store import SQLiteDocumentStore

    nested = tmp_path / "fresh" / "clone" / "docs.db"
    SQLiteDocumentStore(path=str(nested)).upsert([Chunk(id="a", content="x")])
    assert nested.exists()

    cache = tmp_path / "other" / "emb.db"
    CachedEmbedder(_QueryAwareEmbedder(), cache_path=str(cache))
    assert cache.exists()
