import pytest

from rag_workbench.core.types import Chunk
from rag_workbench.modules.llm.mock import MockLLMClient
from rag_workbench.modules.retrieval.agentic import AgenticRetriever
from rag_workbench.modules.retrieval.bm25 import BM25Retriever
from rag_workbench.modules.storage.memory import InMemoryDocumentStore

CHUNKS = [
    Chunk(id="1", content="retrieval augmented generation combines search and LLMs"),
    Chunk(id="2", content="vector databases store dense embeddings for similarity"),
    Chunk(id="3", content="BM25 is a probabilistic keyword ranking function"),
    Chunk(id="4", content="transformers revolutionised natural language processing"),
]


@pytest.fixture
def base():
    ds = InMemoryDocumentStore()
    ds.upsert(CHUNKS)
    return BM25Retriever(document_store=ds)


def test_finish_on_first_try(base):
    llm = MockLLMClient(response='{"action":"finish","reason":"good"}')
    res = AgenticRetriever(base_retriever=base, llm=llm, max_iterations=3).retrieve(
        "retrieval", top_k=5
    )
    assert isinstance(res, list)
    assert all(r.retrieval_method == "agentic" for r in res)


def test_refines_query(base):
    calls = iter(
        ['{"action":"search","query":"BM25 ranking"}', '{"action":"finish","reason":"ok"}']
    )
    llm = MockLLMClient()
    llm.complete = lambda p, system="": next(calls)
    res = AgenticRetriever(base_retriever=base, llm=llm, max_iterations=3).retrieve(
        "ranking", top_k=5
    )
    assert isinstance(res, list)


def test_bad_json_no_crash(base):
    llm = MockLLMClient(response="not json")
    res = AgenticRetriever(base_retriever=base, llm=llm, max_iterations=3).retrieve(
        "query", top_k=5
    )
    assert isinstance(res, list)


def test_deduplicates(base):
    llm = MockLLMClient(response='{"action":"finish","reason":"done"}')
    res = AgenticRetriever(base_retriever=base, llm=llm, max_iterations=3).retrieve(
        "vector", top_k=4
    )
    ids = [r.id for r in res]
    assert len(ids) == len(set(ids))
