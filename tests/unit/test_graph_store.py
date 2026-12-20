import pytest

from rag_workbench.core.types import Entity, Relation
from rag_workbench.modules.graph_store.networkx_store import NetworkXGraphStore


@pytest.fixture
def store():
    return NetworkXGraphStore()


E1 = Entity(id="e1", name="OpenAI", type="ORG", chunk_id="c1")
E2 = Entity(id="e2", name="GPT-4", type="TECH", chunk_id="c1")
E3 = Entity(id="e3", name="RAG", type="CONCEPT", chunk_id="c2")
R1 = Relation(source_entity_id="e1", target_entity_id="e2", relation="DEVELOPED", chunk_id="c1")
R2 = Relation(source_entity_id="e2", target_entity_id="e3", relation="USED_IN", chunk_id="c2")


def test_add_and_count(store):
    store.add_entities([E1, E2, E3])
    assert store.node_count() == 3


def test_add_relations(store):
    store.add_entities([E1, E2, E3])
    store.add_relations([R1, R2])
    assert store.edge_count() == 2


def test_search_by_name(store):
    store.add_entities([E1, E2, E3])
    res = store.search_entities("OpenAI")
    assert len(res) == 1 and res[0].name == "OpenAI"


def test_search_no_match(store):
    store.add_entities([E1, E2])
    assert store.search_entities("Anthropic") == []


def test_neighbors_depth1(store):
    store.add_entities([E1, E2, E3])
    store.add_relations([R1, R2])
    ids = {n.entity.id for n in store.get_neighbors("e1", depth=1)}
    assert "e2" in ids


def test_neighbors_depth2(store):
    store.add_entities([E1, E2, E3])
    store.add_relations([R1, R2])
    ids = {n.entity.id for n in store.get_neighbors("e1", depth=2)}
    assert "e2" in ids and "e3" in ids


def test_get_chunk_entities(store):
    store.add_entities([E1, E2, E3])
    ids = {e.id for e in store.get_chunk_entities("c1")}
    assert ids == {"e1", "e2"}


def test_delete_by_chunk(store):
    store.add_entities([E1, E2, E3])
    store.delete_by_chunk(["c1"])
    assert store.node_count() == 1


def test_relation_ignored_if_entity_missing(store):
    store.add_entities([E1])
    store.add_relations([R1])
    assert store.edge_count() == 0
