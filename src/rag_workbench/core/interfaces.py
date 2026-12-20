from __future__ import annotations

from abc import ABC, abstractmethod

from .types import Chunk, Document, Entity, GenerationResult, GraphNode, Relation, RetrievedChunk


class Ingestor(ABC):
    @abstractmethod
    def ingest(self, source: str) -> list[Document]: ...


class Chunker(ABC):
    @abstractmethod
    def chunk(self, document: Document) -> list[Chunk]: ...


class Embedder(ABC):
    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query. Override when the model needs a query-specific prompt."""
        return self.embed([text])[0]


class DocumentStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk]) -> None: ...
    @abstractmethod
    def get(self, ids: list[str]) -> list[Chunk]: ...
    @abstractmethod
    def get_all(self) -> list[Chunk]: ...
    @abstractmethod
    def delete(self, ids: list[str]) -> None: ...
    @abstractmethod
    def exists(self, id: str) -> bool: ...


class VectorStore(ABC):
    @abstractmethod
    def upsert(self, chunks: list[Chunk]) -> None: ...
    @abstractmethod
    def search(self, vector: list[float], top_k: int) -> list[RetrievedChunk]: ...
    @abstractmethod
    def delete(self, ids: list[str]) -> None: ...


class GraphStore(ABC):
    @abstractmethod
    def add_entities(self, entities: list[Entity]) -> None: ...
    @abstractmethod
    def add_relations(self, relations: list[Relation]) -> None: ...
    @abstractmethod
    def search_entities(self, name: str, top_k: int = 10) -> list[Entity]: ...
    @abstractmethod
    def get_neighbors(self, entity_id: str, depth: int = 1) -> list[GraphNode]: ...
    @abstractmethod
    def get_chunk_entities(self, chunk_id: str) -> list[Entity]: ...
    @abstractmethod
    def delete_by_chunk(self, chunk_ids: list[str]) -> None: ...


class EntityExtractor(ABC):
    @abstractmethod
    def extract(self, chunk: Chunk) -> tuple[list[Entity], list[Relation]]: ...


class QueryProcessor(ABC):
    @abstractmethod
    def process(self, query: str) -> list[str]: ...


class Retriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 10) -> list[RetrievedChunk]: ...


class Reranker(ABC):
    @abstractmethod
    def rerank(
        self, query: str, chunks: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]: ...


class LLMClient(ABC):
    @abstractmethod
    def complete(self, prompt: str, system: str = "") -> str: ...


class Generator(ABC):
    @abstractmethod
    def generate(self, query: str, context: list[RetrievedChunk]) -> GenerationResult: ...


class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, query: str, result: GenerationResult) -> dict: ...
