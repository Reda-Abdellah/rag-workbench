from rag_workbench.core.interfaces import Reranker
from rag_workbench.core.registry import register


@register("reranker", "identity")
class IdentityReranker(Reranker):
    def rerank(self, query, chunks, top_n):
        return chunks[:top_n]
