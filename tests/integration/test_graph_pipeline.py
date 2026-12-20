import os
import tempfile

import pytest

from rag_workbench.orchestrator.pipeline import from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

CONTENT = (
    "OpenAI developed GPT-4, a powerful large language model. "
    "Retrieval Augmented Generation is an AI technique combining "
    "information retrieval with language model generation. "
    "BM25 is a classic keyword ranking function used in search engines."
)


@pytest.fixture
def doc_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(CONTENT)
        return f.name


@pytest.fixture
def graph_pipeline():
    return from_config(
        {
            "pipeline": "graph_test",
            "modules": {
                "ingestor": {"type": "file"},
                "chunker": {"type": "fixed", "chunk_size": 120, "overlap": 20},
                "embedder": {"type": "mock", "dim": 16},
                "document_store": {"type": "memory"},
                "vector_store": {"type": "cosine"},
                "graph_store": {"type": "networkx"},
                "entity_extractor": {"type": "regex"},
                "llm": {"type": "mock", "response": "RAG combines retrieval with generation."},
                "query_processor": {"type": "identity"},
                "retriever": {"type": "graph", "depth": 2},
                "reranker": {"type": "identity"},
                "generator": {"type": "standard", "max_context_chunks": 3},
                "evaluator": {"type": "simple"},
            },
        }
    )


@pytest.fixture
def agentic_pipeline():
    return from_config(
        {
            "pipeline": "agentic_test",
            "modules": {
                "ingestor": {"type": "file"},
                "chunker": {"type": "fixed", "chunk_size": 120, "overlap": 20},
                "embedder": {"type": "mock", "dim": 16},
                "document_store": {"type": "memory"},
                "vector_store": {"type": "cosine"},
                "llm": {"type": "mock", "response": '{"action":"finish","reason":"good"}'},
                "query_processor": {"type": "identity"},
                "retriever": {
                    "type": "agentic",
                    "max_iterations": 2,
                    "min_results": 1,
                    "base_retriever": {
                        "type": "hybrid",
                        "sparse": {"type": "bm25"},
                        "dense": {"type": "dense"},
                    },
                },
                "reranker": {"type": "identity"},
                "generator": {"type": "standard", "max_context_chunks": 3},
            },
        }
    )


def test_graph_builds_entities(doc_file, graph_pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = f.name
    try:
        stats = index_documents(doc_file, graph_pipeline, state_path=db, build_graph=True)
        assert stats["indexed"] == 1 and stats["total_chunks"] > 0
        assert stats["total_entities"] > 0
    finally:
        for p in [doc_file, db]:
            try:
                os.unlink(p)
            except OSError:
                pass


def test_graph_query(doc_file, graph_pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = f.name
    try:
        index_documents(doc_file, graph_pipeline, state_path=db, build_graph=True)
        result = query_pipeline("OpenAI language model", graph_pipeline, top_k=5, top_n=3)
        assert result.answer
    finally:
        for p in [doc_file, db]:
            try:
                os.unlink(p)
            except OSError:
                pass


def test_agentic_end_to_end(doc_file, agentic_pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = f.name
    try:
        index_documents(doc_file, agentic_pipeline, state_path=db)
        result = query_pipeline(
            "retrieval augmented generation", agentic_pipeline, top_k=5, top_n=3
        )
        assert result.answer
        assert all(s.retrieval_method == "agentic" for s in result.sources)
    finally:
        for p in [doc_file, db]:
            try:
                os.unlink(p)
            except OSError:
                pass


def test_graph_incremental_skip(doc_file, graph_pipeline):
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db = f.name
    try:
        index_documents(doc_file, graph_pipeline, state_path=db, build_graph=True)
        stats2 = index_documents(doc_file, graph_pipeline, state_path=db)
        assert stats2["skipped"] == 1 and stats2["total_entities"] == 0
    finally:
        for p in [doc_file, db]:
            try:
                os.unlink(p)
            except OSError:
                pass
