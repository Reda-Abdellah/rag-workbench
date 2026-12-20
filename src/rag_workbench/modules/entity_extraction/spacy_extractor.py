import hashlib

from rag_workbench.core.interfaces import EntityExtractor
from rag_workbench.core.registry import register
from rag_workbench.core.types import Chunk, Entity, Relation


def _eid(chunk_id, name, etype):
    return hashlib.md5(f"{chunk_id}::{name.lower()}::{etype}".encode()).hexdigest()


@register("entity_extractor", "spacy")
class SpacyEntityExtractor(EntityExtractor):
    def __init__(self, model: str = "en_core_web_sm"):
        self.model = model
        self._nlp = None

    def _get(self):
        if self._nlp is None:
            import spacy

            self._nlp = spacy.load(self.model)
        return self._nlp

    def extract(self, chunk: Chunk):
        doc = self._get()(chunk.content)
        seen = {}
        for ent in doc.ents:
            name = ent.text.strip()
            if len(name) < 2:
                continue
            eid = _eid(chunk.id, name, ent.label_)
            if eid not in seen:
                seen[eid] = Entity(
                    id=eid,
                    name=name,
                    type=ent.label_,
                    chunk_id=chunk.id,
                    metadata={"start": ent.start_char, "end": ent.end_char},
                )
        entities = list(seen.values())
        relations = [
            Relation(
                source_entity_id=entities[i].id,
                target_entity_id=entities[j].id,
                relation="CO_OCCURS",
                chunk_id=chunk.id,
            )
            for i in range(len(entities))
            for j in range(i + 1, len(entities))
        ]
        return entities, relations
