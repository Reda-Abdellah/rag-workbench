import pytest

from rag_workbench.core.types import Chunk
from rag_workbench.modules.entity_extraction.regex_extractor import RegexEntityExtractor
from rag_workbench.modules.graph_store.networkx_store import NetworkXGraphStore
from rag_workbench.modules.retrieval.graph import GraphRetriever
from rag_workbench.modules.storage.memory import InMemoryDocumentStore


@pytest.fixture
def retriever():
    gs = NetworkXGraphStore()
    ds = InMemoryDocumentStore()
    ext = RegexEntityExtractor()
    chunks = [
        Chunk(id="c1", content="OpenAI developed GPT-4 large language model"),
        Chunk(id="c2", content="RAG combines retrieval augmented generation"),
        Chunk(id="c3", content="Vector databases store dense embeddings"),
    ]
    ds.upsert(chunks)
    for ch in chunks:
        ents, rels = ext.extract(ch)
        if ents:
            gs.add_entities(ents)
        if rels:
            gs.add_relations(rels)
    return GraphRetriever(graph_store=gs, entity_extractor=ext, document_store=ds, depth=1)


def test_returns_list(retriever):
    res = retriever.retrieve("GPT-4 language model", top_k=5)
    assert isinstance(res, list)


def test_retrieval_method_label(retriever):
    res = retriever.retrieve("GPT-4", top_k=5)
    assert all(r.retrieval_method == "graph" for r in res)


def test_no_crash_on_unknown_query(retriever):
    res = retriever.retrieve("xyz123nonexistent", top_k=5)
    assert isinstance(res, list)


def test_scores_nonnegative(retriever):
    res = retriever.retrieve("OpenAI", top_k=5)
    assert all(r.score >= 0 for r in res)
