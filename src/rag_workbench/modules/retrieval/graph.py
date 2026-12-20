from rag_workbench.core.interfaces import DocumentStore, EntityExtractor, GraphStore, Retriever
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk


@register("retriever", "graph")
class GraphRetriever(Retriever):
    """Entity-graph traversal retriever. Finds chunks by graph proximity."""

    def __init__(
        self,
        graph_store: GraphStore,
        entity_extractor: EntityExtractor,
        document_store: DocumentStore,
        depth: int = 2,
    ):
        self.graph_store = graph_store
        self.extractor = entity_extractor
        self.doc_store = document_store
        self.depth = depth

    def retrieve(self, query, top_k=10):
        from rag_workbench.core.types import Chunk as C

        q_entities, _ = self.extractor.extract(C(id="__query__", content=query))
        if not q_entities:
            return []
        chunk_scores: dict[str, float] = {}
        for qe in q_entities:
            for entity in self.graph_store.search_entities(qe.name, top_k=5):
                cid = entity.chunk_id
                chunk_scores[cid] = max(chunk_scores.get(cid, 0.0), 1.0)
                for hop, node in enumerate(
                    self.graph_store.get_neighbors(entity.id, depth=self.depth)
                ):
                    ncid = node.entity.chunk_id
                    chunk_scores[ncid] = max(chunk_scores.get(ncid, 0.0), 1.0 / (hop + 2))
        if not chunk_scores:
            return []
        sorted_ids = sorted(chunk_scores, key=lambda x: -chunk_scores[x])
        chunks = self.doc_store.get(sorted_ids[: top_k * 2])
        chunk_map = {c.id: c for c in chunks}
        return [
            RetrievedChunk(
                id=c.id,
                content=c.content,
                metadata=dict(c.metadata),
                source=c.source,
                parent_id=c.parent_id,
                chunk_index=c.chunk_index,
                score=chunk_scores[cid],
                retrieval_method="graph",
            )
            for cid in sorted_ids[:top_k]
            if (c := chunk_map.get(cid))
        ]
