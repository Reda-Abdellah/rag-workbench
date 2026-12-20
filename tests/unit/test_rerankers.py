from rag_workbench.core.types import RetrievedChunk
from rag_workbench.modules.llm.mock import MockLLMClient
from rag_workbench.modules.reranking.identity import IdentityReranker
from rag_workbench.modules.reranking.llm_reranker import LLMReranker
from rag_workbench.modules.reranking.mmr import MMRReranker

CHUNKS = [
    RetrievedChunk(id="c1", content="neural nets", score=0.9, embedding=[0.9, 0.1, 0.0]),
    RetrievedChunk(id="c2", content="deep learning", score=0.8, embedding=[0.85, 0.1, 0.0]),
    RetrievedChunk(id="c3", content="search index", score=0.5, embedding=[0.0, 0.0, 1.0]),
]


def test_identity_top_n():
    res = IdentityReranker().rerank("query", CHUNKS, top_n=2)
    assert len(res) == 2 and res[0].id == "c1"


def test_mmr_returns_top_n():
    res = MMRReranker(lambda_=0.5).rerank("query", CHUNKS, top_n=2)
    assert len(res) == 2


def test_mmr_diversity():
    res = MMRReranker(lambda_=0.0).rerank("query", CHUNKS, top_n=2)
    assert res[0].id == "c1"
    assert res[1].id == "c3"


def test_llm_reranker():
    llm = MockLLMClient(response="7")
    res = LLMReranker(llm=llm).rerank("query", CHUNKS, top_n=2)
    assert llm.call_count == 3
    assert all(c.score == 7.0 for c in res)
    assert len(res) == 2
