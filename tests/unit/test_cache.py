import os
import tempfile

from rag_workbench.core.types import GenerationResult, RetrievedChunk
from rag_workbench.orchestrator.cache import QueryCache


def make_result(answer="hello"):
    return GenerationResult(
        answer=answer, sources=[RetrievedChunk(id="c1", content="ctx", score=0.9)]
    )


def test_cache_miss_returns_none():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        assert QueryCache(cache_path=path).get("q") is None
    finally:
        os.unlink(path)


def test_cache_hit():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        c = QueryCache(cache_path=path)
        r = make_result()
        c.set("q", r)
        hit = c.get("q")
        assert hit and hit.answer == "hello"
    finally:
        os.unlink(path)


def test_cache_invalidate():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        c = QueryCache(cache_path=path)
        c.set("q", make_result())
        c.invalidate("q")
        assert c.get("q") is None
    finally:
        os.unlink(path)


def test_cache_stats():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        c = QueryCache(cache_path=path)
        c.set("a", make_result())
        c.set("b", make_result("world"))
        s = c.stats()
        assert s["total_entries"] == 2
    finally:
        os.unlink(path)
