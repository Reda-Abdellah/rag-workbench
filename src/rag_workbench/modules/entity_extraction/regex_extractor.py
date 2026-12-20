import hashlib
import re

from rag_workbench.core.interfaces import EntityExtractor
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Entity, Relation

_PATTERNS = [
    (re.compile(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)+)\b"), "PROPER_NOUN"),
    (re.compile(r"\b([A-Z]{2,})\b"), "ACRONYM"),
    (re.compile(r"\b(\d{4})\b"), "YEAR"),
    (
        re.compile(
            r"\b(retrieval[- ]augmented generation|large language model|vector database|knowledge graph|transformer|embedding|fine[- ]tuning|prompt engineering|chain of thought|RAG|LLM|NLP|NER|API|GPU|CPU)\b",
            re.IGNORECASE,
        ),
        "CONCEPT",
    ),
]


def _eid(chunk_id, name, etype):
    return hashlib.md5(f"{chunk_id}::{name.lower()}::{etype}".encode()).hexdigest()


@register("entity_extractor", "regex")
class RegexEntityExtractor(EntityExtractor):
    def extract(self, chunk: Chunk):
        seen = {}
        for pattern, etype in _PATTERNS:
            for m in pattern.finditer(chunk.content):
                name = m.group(1).strip()
                if len(name) < 2:
                    continue
                eid = _eid(chunk.id, name, etype)
                if eid not in seen:
                    seen[eid] = Entity(id=eid, name=name, type=etype, chunk_id=chunk.id)
        entities = list(seen.values())
        relations = [
            Relation(
                source_entity_id=entities[i].id,
                target_entity_id=entities[j].id,
                relation="RELATED_TO",
                chunk_id=chunk.id,
            )
            for i in range(len(entities))
            for j in range(i + 1, len(entities))
        ]
        return entities, relations
