import os
import tempfile

from rag_workbench.modules.embedding.cached import CachedEmbedder
from rag_workbench.modules.embedding.mock import MockEmbedder


def test_mock_shape():
    assert len(MockEmbedder(dim=8).embed(["hello"])[0]) == 8


def test_mock_deterministic():
    e = MockEmbedder()
    assert e.embed(["hi"]) == e.embed(["hi"])


def test_mock_different_texts():
    e = MockEmbedder()
    assert e.embed(["hello"]) != e.embed(["world"])


def test_mock_normalized():
    vec = MockEmbedder(dim=16).embed(["test"])[0]
    norm = sum(x * x for x in vec) ** 0.5
    assert abs(norm - 1.0) < 0.01


def test_cached_hits():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        inner = MockEmbedder(dim=8)
        c = CachedEmbedder(inner=inner, cache_path=path)
        c.embed(["hello"])
        assert c.cache_stats()["cached_entries"] == 1
        c.embed(["hello"])
        assert c.cache_stats()["cached_entries"] == 1
    finally:
        os.unlink(path)


def test_cached_miss():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        c = CachedEmbedder(inner=MockEmbedder(dim=8), cache_path=path)
        c.embed(["a"])
        c.embed(["b"])
        assert c.cache_stats()["cached_entries"] == 2
    finally:
        os.unlink(path)
