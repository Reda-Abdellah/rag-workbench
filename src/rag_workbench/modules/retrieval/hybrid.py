from rag_workbench.core.interfaces import Retriever
from rag_workbench.core.registry import register


@register("retriever", "hybrid")
class HybridRetriever(Retriever):
    def __init__(
        self, sparse: Retriever, dense: Retriever, k: int = 60, sparse_weight: float = 0.5
    ):
        self.sparse = sparse
        self.dense = dense
        self.k = k
        self.sparse_weight = sparse_weight

    def retrieve(self, query, top_k=10):
        sparse_res = self.sparse.retrieve(query, top_k * 2)
        dense_res = self.dense.retrieve(query, top_k * 2)
        scores: dict[str, float] = {}
        index = {}
        for rank, r in enumerate(sparse_res):
            scores[r.id] = scores.get(r.id, 0) + self.sparse_weight / (self.k + rank + 1)
            index[r.id] = r
        for rank, r in enumerate(dense_res):
            scores[r.id] = scores.get(r.id, 0) + (1 - self.sparse_weight) / (self.k + rank + 1)
            index[r.id] = r
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        results = []
        for id_, score in ranked:
            c = index[id_]
            c.score = score
            c.retrieval_method = "hybrid"
            results.append(c)
        return results
