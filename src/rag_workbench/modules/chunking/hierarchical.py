import hashlib

from rag_workbench.core.interfaces import Chunker
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Document


@register("chunker", "hierarchical")
class HierarchicalChunker(Chunker):
    def __init__(self, parent_size: int = 1024, child_size: int = 256, overlap: int = 32):
        self.parent_size = parent_size
        self.child_size = child_size
        self.overlap = overlap

    def chunk(self, document: Document) -> list[Chunk]:
        text, chunks, ci = document.content, [], 0
        pi = 0
        while pi < len(text):
            pe = min(pi + self.parent_size, len(text))
            pid = hashlib.md5(f"{document.id}:p:{pi}".encode()).hexdigest()
            chunks.append(
                Chunk(
                    id=pid,
                    content=text[pi:pe],
                    source=document.source,
                    chunk_index=ci,
                    metadata={**document.metadata, "level": "parent"},
                )
            )
            ci += 1
            cj = pi
            while cj < pe:
                ce = min(cj + self.child_size, pe)
                cid = hashlib.md5(f"{document.id}:c:{cj}".encode()).hexdigest()
                chunks.append(
                    Chunk(
                        id=cid,
                        content=text[cj:ce],
                        source=document.source,
                        chunk_index=ci,
                        parent_id=pid,
                        metadata={**document.metadata, "level": "child"},
                    )
                )
                ci += 1
                if ce == pe:
                    break
                cj += self.child_size - self.overlap
            if pe == len(text):
                break
            pi += self.parent_size - self.overlap
        return chunks
