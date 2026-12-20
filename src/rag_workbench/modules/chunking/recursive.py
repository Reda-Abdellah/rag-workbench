import hashlib

from rag_workbench.core.interfaces import Chunker
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Document


@register("chunker", "recursive")
class RecursiveChunker(Chunker):
    SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list:
        parts = self._split(document.content)
        return [
            Chunk(
                id=hashlib.md5(f"{document.id}:{i}".encode()).hexdigest(),
                content=part,
                source=document.source,
                chunk_index=i,
                metadata=dict(document.metadata),
            )
            for i, part in enumerate(parts)
        ]

    def _split(self, text: str) -> list:
        if not text.strip():
            return []
        chunks, pending = [], text
        while len(pending) > self.chunk_size:
            split_pos = self.chunk_size
            for sep in self.SEPARATORS:
                if sep == "":
                    break
                pos = pending.rfind(sep, 0, self.chunk_size)
                if pos > 0:
                    split_pos = pos + len(sep)
                    break
            if pending[:split_pos].strip():
                chunks.append(pending[:split_pos])
            pending = pending[max(split_pos - self.overlap, 1) :]
        if pending.strip():
            chunks.append(pending)
        return chunks
