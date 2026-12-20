import os
import tempfile

import pytest

from rag_workbench.orchestrator.pipeline import from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline


@pytest.fixture
def doc_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(
            "BM25 is a bag-of-words retrieval function that ranks documents based on "
            "query terms appearing in each document. It is widely used in search engines "
            "and information retrieval systems. TF-IDF is a related technique that weighs "
            "terms by their frequency and inverse document frequency."
        )
        return f.name


@pytest.fixture
def pipeline():
    return from_config(
        {
            "pipeline": "kw_test",
            "modules": {
                "ingestor": {"type": "file"},
                "chunker": {"type": "fixed", "chunk_size": 80, "overlap": 10},
                "embedder": {"type": "mock", "dim": 8},
                "document_store": {"type": "memory"},
                "query_processor": {"type": "identity"},
                "retriever": {"type": "bm25"},
                "reranker": {"type": "identity"},
                "generator": {"type": "search_engine"},
                "evaluator": {"type": "simple"},
            },
        }
    )


def test_index_and_query(doc_file, pipeline):
    try:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            state_db = f.name
        stats = index_documents(doc_file, pipeline, incremental=True, state_path=state_db)
        assert stats["indexed"] == 1
        assert stats["total_chunks"] > 0

        result = query_pipeline("BM25 retrieval ranking", pipeline, top_k=5, top_n=3)
        assert result.answer
        assert len(result.sources) > 0
    finally:
        for p in [doc_file, state_db]:
            try:
                os.unlink(p)
            except OSError:
                pass


def test_incremental_skip(doc_file, pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        state_db = f.name
    try:
        index_documents(doc_file, pipeline, incremental=True, state_path=state_db)
        stats2 = index_documents(doc_file, pipeline, incremental=True, state_path=state_db)
        assert stats2["skipped"] == 1
        assert stats2["indexed"] == 0
    finally:
        for p in [doc_file, state_db]:
            try:
                os.unlink(p)
            except OSError:
                pass
