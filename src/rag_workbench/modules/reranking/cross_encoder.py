from rag_workbench.core.interfaces import Reranker
from rag_workbench.core.registry import register


@register("reranker", "cross_encoder")
class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    def _get(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query, chunks, top_n):
        if not chunks:
            return []
        scores = self._get().predict([[query, c.content] for c in chunks]).tolist()
        ranked = sorted(zip(chunks, scores), key=lambda x: -x[1])
        for chunk, score in ranked:
            chunk.score = float(score)
        return [c for c, _ in ranked[:top_n]]
