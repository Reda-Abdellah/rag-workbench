from rag_workbench.core.interfaces import Embedder, Retriever, VectorStore
from rag_workbench.core.registry import register


@register("retriever", "dense")
class DenseRetriever(Retriever):
    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query, top_k=10):
        vec = self.embedder.embed_query(query)
        results = self.vector_store.search(vec, top_k)
        for r in results:
            r.retrieval_method = "dense"
        return results
