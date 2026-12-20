import os
import tempfile

import pytest

from rag_workbench.core.types import GenerationResult, RetrievedChunk
from rag_workbench.orchestrator.cache import QueryCache


@pytest.fixture
def cache():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = f.name
    c = QueryCache(pipeline_id="test", cache_path=db, ttl=3600)
    yield c
    os.unlink(db)


RESULT = GenerationResult(
    answer="RAG is retrieval augmented generation",
    sources=[RetrievedChunk(id="s1", content="context", score=0.9, retrieval_method="hybrid")],
)


def test_miss_returns_none(cache):
    assert cache.get("what is RAG?") is None


def test_set_and_get(cache):
    cache.set("what is RAG?", RESULT)
    hit = cache.get("what is RAG?")
    assert hit is not None
    assert hit.answer == RESULT.answer


def test_sources_preserved(cache):
    cache.set("q", RESULT)
    hit = cache.get("q")
    assert len(hit.sources) == 1
    assert hit.sources[0].score == 0.9


def test_different_queries_isolated(cache):
    cache.set("q1", RESULT)
    assert cache.get("q2") is None


def test_clear(cache):
    cache.set("q", RESULT)
    cache.clear()
    assert cache.get("q") is None


def test_stats(cache):
    cache.set("q1", RESULT)
    cache.set("q2", RESULT)
    s = cache.stats()
    assert s["total_entries"] == 2
    assert s["fresh_entries"] == 2
