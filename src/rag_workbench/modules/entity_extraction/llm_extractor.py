from __future__ import annotations

import hashlib
import json

from rag_workbench.core.interfaces import EntityExtractor, LLMClient
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Entity, Relation

_SYSTEM = (
    "Extract named entities and their relations from text. "
    "Return ONLY valid JSON: "
    '{"entities":[{"name":"...","type":"PERSON|ORG|CONCEPT|LOC|TECH|OTHER"}],'
    '"relations":[{"source":"...","target":"...","relation":"..."}]}'
)


def _eid(chunk_id, name, etype):
    return hashlib.md5(f"{chunk_id}::{name.lower()}::{etype}".encode()).hexdigest()


@register("entity_extractor", "llm")
class LLMEntityExtractor(EntityExtractor):
    def __init__(self, llm: LLMClient, max_chars: int = 1500):
        self.llm = llm
        self.max_chars = max_chars

    def extract(self, chunk: Chunk):
        prompt = "Extract entities and relations from:\n\n" + chunk.content[: self.max_chars]
        try:
            raw = self.llm.complete(prompt, system=_SYSTEM).strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:]).rstrip("` \n")
            data = json.loads(raw)
        except Exception:
            return [], []

        name_to_id: dict = {}
        entities: list = []
        for e in data.get("entities", []):
            name = str(e.get("name", "")).strip()
            etype = str(e.get("type", "OTHER")).strip().upper()
            if not name:
                continue
            eid = _eid(chunk.id, name, etype)
            name_to_id[name.lower()] = eid
            entities.append(Entity(id=eid, name=name, type=etype, chunk_id=chunk.id))

        relations: list = []
        for r in data.get("relations", []):
            src = str(r.get("source", "")).lower()
            tgt = str(r.get("target", "")).lower()
            rel = str(r.get("relation", "RELATED_TO")).upper()
            if src in name_to_id and tgt in name_to_id:
                relations.append(
                    Relation(
                        source_entity_id=name_to_id[src],
                        target_entity_id=name_to_id[tgt],
                        relation=rel,
                        chunk_id=chunk.id,
                    )
                )
        return entities, relations
