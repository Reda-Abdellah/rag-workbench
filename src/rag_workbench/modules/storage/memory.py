from rag_workbench.core.interfaces import DocumentStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk


@register("document_store", "memory")
class InMemoryDocumentStore(DocumentStore):
    def __init__(self):
        self._store: dict[str, Chunk] = {}

    def upsert(self, chunks):
        for c in chunks:
            self._store[c.id] = c

    def get(self, ids):
        return [self._store[i] for i in ids if i in self._store]

    def get_all(self):
        return list(self._store.values())

    def delete(self, ids):
        for i in ids:
            self._store.pop(i, None)

    def exists(self, id):
        return id in self._store
