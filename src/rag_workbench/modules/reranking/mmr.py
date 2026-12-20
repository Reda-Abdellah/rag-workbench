from rag_workbench.core.interfaces import Reranker
from rag_workbench.core.registry import register


def _cos(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


@register("reranker", "mmr")
class MMRReranker(Reranker):
    def __init__(self, lambda_: float = 0.5):
        self.lambda_ = lambda_

    def rerank(self, query, chunks, top_n):
        if not chunks:
            return []
        if not any(c.embedding for c in chunks):
            return chunks[:top_n]
        selected, remaining = [], list(range(len(chunks)))
        while remaining and len(selected) < top_n:
            best, best_score = -1, float("-inf")
            for i in remaining:
                if not chunks[i].embedding:
                    continue
                rel = chunks[i].score
                red = max(
                    (
                        _cos(chunks[i].embedding, chunks[j].embedding)
                        for j in selected
                        if chunks[j].embedding
                    ),
                    default=0.0,
                )
                score = self.lambda_ * rel - (1 - self.lambda_) * red
                if score > best_score:
                    best, best_score = i, score
            if best == -1:
                break
            selected.append(best)
            remaining.remove(best)
        return [chunks[i] for i in selected]
