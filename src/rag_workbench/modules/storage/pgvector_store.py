from rag_workbench.core.interfaces import VectorStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import RetrievedChunk


@register("vector_store", "pgvector")
class PgVectorStore(VectorStore):
    def __init__(self, dsn: str = "", collection: str = "rag_chunks", vector_size: int = 768):
        self.dsn = dsn
        self.collection = collection
        self.vector_size = vector_size
        self._engine = None

    def _get(self):
        if self._engine is None:
            from sqlalchemy import create_engine, text

            self._engine = create_engine(self.dsn)
            with self._engine.connect() as c:
                c.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                c.execute(
                    text(
                        f"CREATE TABLE IF NOT EXISTS {self.collection} (id TEXT PRIMARY KEY, content TEXT, source TEXT, parent_id TEXT, chunk_index INTEGER, metadata JSONB, embedding vector({self.vector_size}))"
                    )
                )
                c.commit()
        return self._engine

    def upsert(self, chunks):
        import json

        from sqlalchemy import text

        with self._get().connect() as c:
            for ch in chunks:
                if not ch.embedding:
                    continue
                vec = "[" + ",".join(str(v) for v in ch.embedding) + "]"
                c.execute(
                    text(
                        f"INSERT INTO {self.collection} (id,content,source,parent_id,chunk_index,metadata,embedding) VALUES (:id,:content,:source,:pid,:ci,:meta::jsonb,:vec::vector) ON CONFLICT(id) DO UPDATE SET content=EXCLUDED.content,embedding=EXCLUDED.embedding"
                    ),
                    {
                        "id": ch.id,
                        "content": ch.content,
                        "source": ch.source,
                        "pid": ch.parent_id,
                        "ci": ch.chunk_index,
                        "meta": json.dumps(ch.metadata),
                        "vec": vec,
                    },
                )
            c.commit()

    def search(self, vector, top_k=10):
        from sqlalchemy import text

        vec = "[" + ",".join(str(v) for v in vector) + "]"
        with self._get().connect() as c:
            rows = c.execute(
                text(
                    f"SELECT id,content,source,parent_id,chunk_index,metadata, 1-(embedding<=>:vec::vector) AS score FROM {self.collection} ORDER BY embedding<=>:vec::vector LIMIT :k"
                ),
                {"vec": vec, "k": top_k},
            ).fetchall()
        return [
            RetrievedChunk(
                id=r[0],
                content=r[1],
                source=r[2],
                parent_id=r[3],
                chunk_index=r[4] or 0,
                metadata=r[5] or {},
                score=float(r[6]),
                retrieval_method="pgvector",
            )
            for r in rows
        ]

    def delete(self, ids):
        from sqlalchemy import text

        with self._get().connect() as c:
            for id_ in ids:
                c.execute(text(f"DELETE FROM {self.collection} WHERE id=:id"), {"id": id_})
            c.commit()
