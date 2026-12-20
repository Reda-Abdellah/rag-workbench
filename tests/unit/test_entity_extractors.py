from rag_workbench.core.types import Chunk
from rag_workbench.modules.entity_extraction.llm_extractor import LLMEntityExtractor
from rag_workbench.modules.entity_extraction.regex_extractor import RegexEntityExtractor
from rag_workbench.modules.llm.mock import MockLLMClient

CHUNK = Chunk(
    id="c1",
    content="OpenAI developed GPT-4, a large language model. "
    "RAG combines retrieval-augmented generation with LLMs in 2024.",
)


def test_regex_extracts_entities():
    entities, _ = RegexEntityExtractor().extract(CHUNK)
    assert len(entities) > 0
    assert all(e.chunk_id == "c1" for e in entities)


def test_regex_ids_unique():
    entities, _ = RegexEntityExtractor().extract(CHUNK)
    ids = [e.id for e in entities]
    assert len(ids) == len(set(ids))


def test_regex_empty_chunk():
    entities, relations = RegexEntityExtractor().extract(Chunk(id="x", content=""))
    assert isinstance(entities, list) and isinstance(relations, list)


def test_llm_extractor_parses_json():
    resp = (
        '{"entities":[{"name":"OpenAI","type":"ORG"},{"name":"GPT-4","type":"TECH"}],'
        '"relations":[{"source":"openai","target":"gpt-4","relation":"DEVELOPED"}]}'
    )
    ext = LLMEntityExtractor(llm=MockLLMClient(response=resp))
    entities, relations = ext.extract(CHUNK)
    assert len(entities) == 2
    assert len(relations) == 1
    assert relations[0].relation == "DEVELOPED"


def test_llm_extractor_bad_json():
    ext = LLMEntityExtractor(llm=MockLLMClient(response="not json"))
    entities, relations = ext.extract(CHUNK)
    assert entities == [] and relations == []
