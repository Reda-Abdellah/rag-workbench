from rag_workbench.core.interfaces import Evaluator
from rag_workbench.core.registry import register


@register("evaluator", "ragas")
class RAGASEvaluator(Evaluator):
    def __init__(self, llm_name: str = "gpt-4o-mini", api_key: str = ""):
        self.llm_name = llm_name
        self.api_key = api_key

    def evaluate(self, query, result):
        try:
            from datasets import Dataset
            from ragas import evaluate
            from ragas.metrics import answer_relevancy, context_recall, faithfulness

            data = {
                "question": [query],
                "answer": [result.answer],
                "contexts": [[c.content for c in result.sources]],
                "ground_truth": [result.metadata.get("ground_truth", "")],
            }
            scores = evaluate(
                Dataset.from_dict(data), metrics=[faithfulness, answer_relevancy, context_recall]
            )
            metrics = dict(scores)
            result.metadata["eval"] = metrics
            return metrics
        except ImportError as e:
            raise RuntimeError("pip install ragas datasets") from e
