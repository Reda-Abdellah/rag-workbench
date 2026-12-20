import os
import tempfile

from rag_workbench.core.types import Chunk
from rag_workbench.modules.storage.cosine import InMemoryCosineVectorStore
from rag_workbench.modules.storage.memory import InMemoryDocumentStore

CHUNKS = [
    Chunk(id="c1", content="hello world", embedding=[0.5, 0.5]),
    Chunk(id="c2", content="foo bar", embedding=[0.1, 0.9]),
]


def test_memory_upsert_get():
    ds = InMemoryDocumentStore()
    ds.upsert(CHUNKS)
    r = ds.get(["c1"])
    assert len(r) == 1 and r[0].id == "c1"


def test_memory_get_all():
    ds = InMemoryDocumentStore()
    ds.upsert(CHUNKS)
    assert len(ds.get_all()) == 2


def test_memory_delete():
    ds = InMemoryDocumentStore()
    ds.upsert(CHUNKS)
    ds.delete(["c1"])
    assert not ds.exists("c1")


def test_memory_exists():
    ds = InMemoryDocumentStore()
    ds.upsert(CHUNKS)
    assert ds.exists("c1") and not ds.exists("x")


def test_cosine_search():
    vs = InMemoryCosineVectorStore()
    vs.upsert(CHUNKS)
    r = vs.search([0.5, 0.5], top_k=1)
    assert len(r) == 1 and r[0].id == "c1"


def test_cosine_delete():
    vs = InMemoryCosineVectorStore()
    vs.upsert(CHUNKS)
    vs.delete(["c1"])
    r = vs.search([0.5, 0.5], top_k=2)
    assert all(r_.id != "c1" for r_ in r)


def test_sqlite_store():
    from rag_workbench.modules.storage.sqlite_store import SQLiteDocumentStore

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        s = SQLiteDocumentStore(path=path)
        s.upsert(CHUNKS)
        assert len(s.get(["c1", "c2"])) == 2
        s.delete(["c1"])
        assert not s.exists("c1")
    finally:
        os.unlink(path)
