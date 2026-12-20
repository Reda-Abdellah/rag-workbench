from rag_workbench.core.types import RetrievedChunk
from rag_workbench.modules.evaluation.simple import SimpleEvaluator
from rag_workbench.modules.generation.chain_of_thought import ChainOfThoughtGenerator
from rag_workbench.modules.generation.search_engine import SearchEngineGenerator
from rag_workbench.modules.generation.standard import StandardGenerator
from rag_workbench.modules.llm.mock import MockLLMClient

CTX = [
    RetrievedChunk(
        id="1",
        content="RAG stands for Retrieval Augmented Generation",
        score=0.9,
        source="doc1.txt",
    ),
    RetrievedChunk(
        id="2",
        content="It combines search with language model generation",
        score=0.8,
        source="doc2.txt",
    ),
]
QUERY = "What is RAG?"


def test_search_engine_no_llm():
    result = SearchEngineGenerator().generate(QUERY, CTX)
    assert "Top 2" in result.answer
    assert len(result.sources) == 2


def test_search_engine_empty_context():
    result = SearchEngineGenerator().generate(QUERY, [])
    assert result.answer is not None


def test_standard_calls_llm():
    llm = MockLLMClient(response="RAG is Retrieval Augmented Generation.")
    result = StandardGenerator(llm=llm).generate(QUERY, CTX)
    assert "RAG" in result.answer
    assert llm.call_count == 1
    assert len(result.sources) == 2


def test_standard_respects_max_chunks():
    llm = MockLLMClient()
    result = StandardGenerator(llm=llm, max_context_chunks=1).generate(QUERY, CTX)
    assert len(result.sources) == 1


def test_cot_metadata():
    result = ChainOfThoughtGenerator(MockLLMClient()).generate(QUERY, CTX)
    assert result.metadata.get("mode") == "chain_of_thought"


def test_evaluator_metrics_range():
    from rag_workbench.core.types import GenerationResult

    result = GenerationResult(answer="RAG is retrieval augmented generation", sources=CTX)
    metrics = SimpleEvaluator().evaluate(QUERY, result)
    for v in metrics.values():
        assert 0.0 <= v <= 1.0


def test_evaluator_sets_faithfulness():
    from rag_workbench.core.types import GenerationResult

    result = GenerationResult(answer="RAG combines retrieval", sources=CTX)
    SimpleEvaluator().evaluate(QUERY, result)
    assert result.faithfulness_score is not None
