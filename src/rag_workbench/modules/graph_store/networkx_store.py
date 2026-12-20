from __future__ import annotations

import json
import pathlib

from rag_workbench.core.interfaces import GraphStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import Entity, GraphNode


@register("graph_store", "networkx")
class NetworkXGraphStore(GraphStore):
    def __init__(self, persist_path: str = ""):
        self.persist_path = persist_path
        self._g = None
        self._load()

    def _graph(self):
        if self._g is None:
            import networkx as nx

            self._g = nx.DiGraph()
        return self._g

    def _load(self):
        if self.persist_path and pathlib.Path(self.persist_path).exists():
            try:
                from networkx.readwrite import json_graph

                with open(self.persist_path) as f:
                    self._g = json_graph.node_link_graph(json.load(f))
            except Exception:
                self._g = None

    def _save(self):
        if self.persist_path:
            from networkx.readwrite import json_graph

            with open(self.persist_path, "w") as f:
                json.dump(json_graph.node_link_data(self._g), f)

    def add_entities(self, entities):
        g = self._graph()
        for e in entities:
            g.add_node(e.id, name=e.name, type=e.type, chunk_id=e.chunk_id, metadata=e.metadata)
        self._save()

    def add_relations(self, relations):
        g = self._graph()
        for r in relations:
            if r.source_entity_id in g and r.target_entity_id in g:
                g.add_edge(
                    r.source_entity_id,
                    r.target_entity_id,
                    relation=r.relation,
                    chunk_id=r.chunk_id,
                    weight=r.weight,
                )
        self._save()

    def search_entities(self, name, top_k=10):
        nl = name.lower()
        return [
            Entity(
                id=nid,
                name=a.get("name", ""),
                type=a.get("type", ""),
                chunk_id=a.get("chunk_id", ""),
                metadata=a.get("metadata", {}),
            )
            for nid, a in self._graph().nodes(data=True)
            if nl in a.get("name", "").lower()
        ][:top_k]

    def get_neighbors(self, entity_id, depth=1):
        g = self._graph()
        if entity_id not in g:
            return []
        visited = set()
        current = {entity_id}
        for _ in range(depth):
            nxt = set()
            for nid in current:
                nxt.update(g.successors(nid))
                nxt.update(g.predecessors(nid))
            current = nxt - visited - {entity_id}
            visited.update(nxt)
        return [
            GraphNode(
                entity=Entity(
                    id=nid,
                    name=g.nodes[nid].get("name", ""),
                    type=g.nodes[nid].get("type", ""),
                    chunk_id=g.nodes[nid].get("chunk_id", ""),
                    metadata=g.nodes[nid].get("metadata", {}),
                ),
                neighbors=list(g.successors(nid)) + list(g.predecessors(nid)),
            )
            for nid in visited
            if nid in g
        ]

    def get_chunk_entities(self, chunk_id):
        return [
            Entity(
                id=nid,
                name=a.get("name", ""),
                type=a.get("type", ""),
                chunk_id=a.get("chunk_id", ""),
            )
            for nid, a in self._graph().nodes(data=True)
            if a.get("chunk_id") == chunk_id
        ]

    def delete_by_chunk(self, chunk_ids):
        g = self._graph()
        ids = set(chunk_ids)
        g.remove_nodes_from([nid for nid, a in g.nodes(data=True) if a.get("chunk_id") in ids])
        self._save()

    def node_count(self):
        return self._graph().number_of_nodes()

    def edge_count(self):
        return self._graph().number_of_edges()
