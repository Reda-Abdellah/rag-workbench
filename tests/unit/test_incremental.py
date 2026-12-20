import os
import tempfile

from rag_workbench.core.types import Chunk
from rag_workbench.orchestrator.incremental import IncrementalIndexer


def test_new_source_not_unchanged():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        assert not IncrementalIndexer(path).is_unchanged("src", "content")
    finally:
        os.unlink(path)


def test_unchanged_after_commit():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        i = IncrementalIndexer(path)
        i.commit("src", "content", [Chunk(id="c1", content="content")])
        assert i.is_unchanged("src", "content")
    finally:
        os.unlink(path)


def test_changed_after_content_change():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        i = IncrementalIndexer(path)
        i.commit("src", "old", [Chunk(id="c1", content="old")])
        assert not i.is_unchanged("src", "new")
    finally:
        os.unlink(path)


def test_stale_chunk_ids():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    try:
        i = IncrementalIndexer(path)
        i.commit("src", "c", [Chunk(id="c1", content="c"), Chunk(id="c2", content="c")])
        assert set(i.get_stale_chunk_ids("src")) == {"c1", "c2"}
    finally:
        os.unlink(path)
