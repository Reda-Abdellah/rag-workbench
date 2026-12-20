from rag_workbench.core.interfaces import Evaluator
from rag_workbench.core.registry import register


@register("evaluator", "deepeval")
class DeepEvalEvaluator(Evaluator):
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = ""):
        self.model = model
        self.api_key = api_key

    def evaluate(self, query, result):
        try:
            from deepeval import evaluate as deval
            from deepeval.metrics import AnswerRelevancyMetric, HallucinationMetric
            from deepeval.test_case import LLMTestCase

            tc = LLMTestCase(
                input=query,
                actual_output=result.answer,
                context=[c.content for c in result.sources],
            )
            h = HallucinationMetric(model=self.model)
            r = AnswerRelevancyMetric(model=self.model)
            deval([tc], metrics=[h, r])
            metrics = {"hallucination": h.score, "answer_relevancy": r.score}
            result.metadata["eval"] = metrics
            return metrics
        except ImportError as e:
            raise RuntimeError("pip install deepeval") from e
