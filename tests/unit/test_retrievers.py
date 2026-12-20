import pytest

from rag_workbench.core.types import Chunk
from rag_workbench.modules.embedding.mock import MockEmbedder
from rag_workbench.modules.retrieval.bm25 import BM25Retriever
from rag_workbench.modules.retrieval.dense import DenseRetriever
from rag_workbench.modules.retrieval.hybrid import HybridRetriever
from rag_workbench.modules.retrieval.tfidf import TFIDFRetriever
from rag_workbench.modules.storage.cosine import InMemoryCosineVectorStore
from rag_workbench.modules.storage.memory import InMemoryDocumentStore

CHUNKS = [
    Chunk(id="c1", content="machine learning neural networks", embedding=[0.9, 0.1, 0.0]),
    Chunk(id="c2", content="information retrieval search engines", embedding=[0.0, 0.5, 0.8]),
    Chunk(id="c3", content="database storage indexing", embedding=[0.1, 0.9, 0.1]),
]


@pytest.fixture
def ds():
    store = InMemoryDocumentStore()
    store.upsert(CHUNKS)
    return store


@pytest.fixture
def vs():
    store = InMemoryCosineVectorStore()
    store.upsert(CHUNKS)
    return store


def test_bm25_returns_results(ds):
    assert len(BM25Retriever(ds).retrieve("machine learning")) > 0


def test_bm25_no_match(ds):
    assert BM25Retriever(ds).retrieve("xyzzy") == []


def test_bm25_method_label(ds):
    for r in BM25Retriever(ds).retrieve("search"):
        assert r.retrieval_method == "bm25"


def test_tfidf_returns_results(ds):
    assert len(TFIDFRetriever(ds).retrieve("retrieval")) > 0


def test_dense_returns_results(vs):
    e = MockEmbedder(dim=3)
    dr = DenseRetriever(embedder=e, vector_store=vs)
    r = dr.retrieve("query", top_k=2)
    assert len(r) <= 2


def test_hybrid_deduplicates(ds, vs):
    e = MockEmbedder(dim=3)
    sparse = BM25Retriever(ds)
    dense = DenseRetriever(embedder=e, vector_store=vs)
    h = HybridRetriever(sparse=sparse, dense=dense)
    res = h.retrieve("search", top_k=3)
    assert len(res) == len({r.id for r in res})
