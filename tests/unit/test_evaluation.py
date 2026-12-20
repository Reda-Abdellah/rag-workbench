from rag_workbench.core.types import GenerationResult, RetrievedChunk
from rag_workbench.modules.evaluation.simple import SimpleEvaluator


def test_simple_evaluator():
    r = GenerationResult(
        answer="Paris is the capital of France",
        sources=[RetrievedChunk(id="c1", content="Paris is the capital of France", score=0.9)],
    )
    m = SimpleEvaluator().evaluate("capital of France", r)
    assert "faithfulness" in m
    assert 0 <= m["faithfulness"] <= 1


def test_simple_stores_score():
    r = GenerationResult(
        answer="The cat sat on the mat",
        sources=[RetrievedChunk(id="c1", content="the cat sat", score=0.9)],
    )
    SimpleEvaluator().evaluate("cat", r)
    assert r.faithfulness_score is not None
