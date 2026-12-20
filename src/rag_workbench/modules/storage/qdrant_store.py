from rag_workbench.core.interfaces import VectorStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk


@register("vector_store", "qdrant")
class QdrantVectorStore(VectorStore):
    def __init__(
        self,
        collection: str = "rag",
        path: str = ":memory:",
        url: str = "",
        api_key: str = "",
        vector_size: int = 768,
    ):
        self.collection = collection
        self.vector_size = vector_size
        self._path = path
        self._url = url
        self._api_key = api_key
        self._client = None

    def _get(self):
        if self._client is None:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self._client = (
                QdrantClient(url=self._url, api_key=self._api_key or None)
                if self._url
                else QdrantClient(location=":memory:")
                if self._path == ":memory:"
                else QdrantClient(path=self._path)
            )
            existing = [c.name for c in self._client.get_collections().collections]
            if self.collection not in existing:
                self._client.create_collection(
                    self.collection,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                )
        return self._client

    def upsert(self, chunks):
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=abs(hash(ch.id)) % (2**63),
                vector=ch.embedding,
                payload={
                    "content": ch.content,
                    "source": ch.source,
                    "parent_id": ch.parent_id,
                    "chunk_index": ch.chunk_index,
                    **ch.metadata,
                },
            )
            for ch in chunks
            if ch.embedding
        ]
        if points:
            self._get().upsert(collection_name=self.collection, points=points)

    def search(self, vector, top_k=10):
        response = self._get().query_points(
            collection_name=self.collection, query=vector, limit=top_k
        )
        results = []
        for h in response.points:
            p = dict(h.payload or {})
            results.append(
                RetrievedChunk(
                    id=str(h.id),
                    content=p.pop("content", ""),
                    source=p.pop("source", None),
                    parent_id=p.pop("parent_id", None),
                    chunk_index=p.pop("chunk_index", 0),
                    metadata=p,
                    score=h.score,
                    retrieval_method="qdrant",
                )
            )
        return results

    def delete(self, ids):
        from qdrant_client.models import PointIdsList

        self._get().delete(
            collection_name=self.collection,
            points_selector=PointIdsList(points=[abs(hash(i)) % (2**63) for i in ids]),
        )
