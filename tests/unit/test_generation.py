from rag_workbench.core.types import RetrievedChunk
from rag_workbench.modules.generation.chain_of_thought import ChainOfThoughtGenerator
from rag_workbench.modules.generation.search_engine import SearchEngineGenerator
from rag_workbench.modules.generation.standard import StandardGenerator
from rag_workbench.modules.llm.mock import MockLLMClient

CTX = [
    RetrievedChunk(id="c1", content="Paris is the capital of France", score=0.9, source="wiki.txt"),
    RetrievedChunk(id="c2", content="France is in Western Europe", score=0.7, source="wiki.txt"),
]


def test_search_engine():
    r = SearchEngineGenerator().generate("capital of France", CTX)
    assert r.answer
    assert len(r.sources) == 2


def test_standard():
    r = StandardGenerator(llm=MockLLMClient()).generate("capital of France", CTX)
    assert r.answer


def test_cot():
    r = ChainOfThoughtGenerator(llm=MockLLMClient()).generate("capital?", CTX)
    assert r.metadata.get("mode") == "chain_of_thought"


def test_standard_sources_capped():
    many = [RetrievedChunk(id=f"c{i}", content=f"content {i}", score=0.5) for i in range(10)]
    r = StandardGenerator(llm=MockLLMClient(), max_context_chunks=3).generate("q", many)
    assert len(r.sources) == 3
