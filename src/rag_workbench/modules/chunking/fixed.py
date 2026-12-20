import hashlib

from rag_workbench.core.interfaces import Chunker
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Document


@register("chunker", "fixed")
class FixedSizeChunker(Chunker):
    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[Chunk]:
        text, chunks, i = document.content, [], 0
        while i < len(text):
            end = min(i + self.chunk_size, len(text))
            cid = hashlib.md5(f"{document.id}:{i}".encode()).hexdigest()
            chunks.append(
                Chunk(
                    id=cid,
                    content=text[i:end],
                    source=document.source,
                    chunk_index=len(chunks),
                    metadata=dict(document.metadata),
                )
            )
            if end == len(text):
                break
            i += self.chunk_size - self.overlap
        return chunks
