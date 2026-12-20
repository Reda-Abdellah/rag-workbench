from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Document:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None


@dataclass
class Chunk:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None
    parent_id: Optional[str] = None
    chunk_index: int = 0
    embedding: Optional[list[float]] = None


@dataclass
class RetrievedChunk:
    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: Optional[str] = None
    parent_id: Optional[str] = None
    chunk_index: int = 0
    embedding: Optional[list[float]] = None
    score: float = 0.0
    retrieval_method: str = ""


@dataclass
class GenerationResult:
    answer: str
    sources: list[RetrievedChunk] = field(default_factory=list)
    verified: bool = False
    faithfulness_score: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Entity:
    id: str
    name: str
    type: str
    chunk_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    source_entity_id: str
    target_entity_id: str
    relation: str
    chunk_id: str
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphNode:
    entity: Entity
    chunk: Optional[Chunk] = None
    neighbors: list[str] = field(default_factory=list)
