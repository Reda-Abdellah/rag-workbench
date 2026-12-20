import os
import tempfile

import pytest

from rag_workbench.orchestrator.cache import QueryCache
from rag_workbench.orchestrator.pipeline import from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

CONTENT = (
    "Retrieval Augmented Generation (RAG) is an AI framework that retrieves "
    "relevant documents from a knowledge base and uses them as context for "
    "a large language model to generate accurate, grounded answers. "
    "It reduces hallucinations by grounding responses in retrieved evidence."
)


@pytest.fixture
def doc_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(CONTENT)
        return f.name


@pytest.fixture
def rag_pipeline():
    return from_config(
        {
            "pipeline": "rag_test",
            "modules": {
                "ingestor": {"type": "file"},
                "chunker": {"type": "recursive", "chunk_size": 120, "overlap": 20},
                "embedder": {"type": "mock", "dim": 16},
                "document_store": {"type": "memory"},
                "vector_store": {"type": "cosine"},
                "llm": {
                    "type": "mock",
                    "response": "RAG reduces hallucinations by grounding answers.",
                },
                "query_processor": {"type": "identity"},
                "retriever": {
                    "type": "hybrid",
                    "sparse": {"type": "bm25"},
                    "dense": {"type": "dense"},
                },
                "reranker": {"type": "identity"},
                "generator": {"type": "standard", "max_context_chunks": 3},
                "evaluator": {"type": "simple"},
            },
        }
    )


def test_full_rag_cycle(doc_file, rag_pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        state_db = f.name
    try:
        stats = index_documents(doc_file, rag_pipeline, incremental=True, state_path=state_db)
        assert stats["total_chunks"] > 0

        result = query_pipeline(
            "How does RAG reduce hallucinations?", rag_pipeline, top_k=5, top_n=3, evaluate=True
        )
        assert result.answer
        assert "eval" in result.metadata
        assert 0.0 <= result.metadata["eval"]["faithfulness"] <= 1.0
    finally:
        for p in [doc_file, state_db]:
            try:
                os.unlink(p)
            except OSError:
                pass


def test_query_cache_integration(doc_file, rag_pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        state_db = f.name
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        cache_db = f.name
    try:
        index_documents(doc_file, rag_pipeline, incremental=True, state_path=state_db)
        cache = QueryCache(pipeline_id="rag_test", cache_path=cache_db, ttl=3600)
        q = "What is RAG?"
        r1 = query_pipeline(q, rag_pipeline, use_cache=True, cache=cache)
        r2 = query_pipeline(q, rag_pipeline, use_cache=True, cache=cache)
        assert r1.answer == r2.answer
        assert cache.stats()["fresh_entries"] == 1
    finally:
        for p in [doc_file, state_db, cache_db]:
            try:
                os.unlink(p)
            except OSError:
                pass


def test_multi_query_pipeline(doc_file):
    pipeline = from_config(
        {
            "pipeline": "mq_test",
            "modules": {
                "ingestor": {"type": "file"},
                "chunker": {"type": "fixed", "chunk_size": 120, "overlap": 20},
                "embedder": {"type": "mock", "dim": 16},
                "document_store": {"type": "memory"},
                "vector_store": {"type": "cosine"},
                "llm": {
                    "type": "mock",
                    "response": "query variant one\nquery variant two\nquery variant three",
                },
                "query_processor": {"type": "multi_query", "n": 3},
                "retriever": {
                    "type": "hybrid",
                    "sparse": {"type": "bm25"},
                    "dense": {"type": "dense"},
                },
                "reranker": {"type": "mmr", "lambda_": 0.5},
                "generator": {"type": "search_engine"},
            },
        }
    )
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        state_db = f.name
    try:
        index_documents(doc_file, pipeline, incremental=True, state_path=state_db)
        result = query_pipeline("What is RAG?", pipeline, top_k=5, top_n=3)
        assert result.answer
    finally:
        for p in [doc_file, state_db]:
            try:
                os.unlink(p)
            except OSError:
                pass
