from rag_workbench.core.interfaces import VectorStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk


@register("vector_store", "chroma")
class ChromaVectorStore(VectorStore):
    def __init__(self, collection: str = "rag", path: str = ".chroma"):
        self.collection_name = collection
        self.path = path
        self._col = None

    def _get(self):
        if self._col is None:
            import chromadb

            self._col = chromadb.PersistentClient(path=self.path).get_or_create_collection(
                self.collection_name
            )
        return self._col

    def upsert(self, chunks):
        ids, embs, docs, metas = [], [], [], []
        for ch in chunks:
            if not ch.embedding:
                continue
            ids.append(ch.id)
            embs.append(ch.embedding)
            docs.append(ch.content)
            metas.append(
                {
                    k: str(v)
                    for k, v in {
                        "source": ch.source or "",
                        "parent_id": ch.parent_id or "",
                        "chunk_index": ch.chunk_index,
                        **ch.metadata,
                    }.items()
                }
            )
        if ids:
            self._get().upsert(ids=ids, embeddings=embs, documents=docs, metadatas=metas)

    def search(self, vector, top_k=10):
        col = self._get()
        n = min(top_k, col.count() or 1)
        res = col.query(query_embeddings=[vector], n_results=n)
        return [
            RetrievedChunk(
                id=id_,
                content=doc,
                metadata=meta,
                source=meta.get("source"),
                parent_id=meta.get("parent_id") or None,
                chunk_index=int(meta.get("chunk_index", 0)),
                score=1 - dist,
                retrieval_method="chroma",
            )
            for id_, doc, meta, dist in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]

    def delete(self, ids):
        self._get().delete(ids=ids)
