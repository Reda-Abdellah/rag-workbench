import re

from rag_workbench.core.interfaces import Evaluator
from rag_workbench.core.registry import register


def _tok(t):
    return set(re.findall(r"[a-z0-9]+", t.lower()))


@register("evaluator", "simple")
class SimpleEvaluator(Evaluator):
    def evaluate(self, query, result):
        ans = _tok(result.answer)
        ctx = _tok(" ".join(c.content for c in result.sources))
        q = _tok(query)
        faith = len(ans & ctx) / len(ans) if ans else 0.0
        recall = len(q & ctx) / len(q) if q else 0.0
        relevance = len(q & ans) / len(q) if q else 0.0
        metrics = {
            "faithfulness": round(faith, 3),
            "context_recall": round(recall, 3),
            "answer_relevance": round(relevance, 3),
        }
        result.faithfulness_score = faith
        result.metadata["eval"] = metrics
        return metrics
