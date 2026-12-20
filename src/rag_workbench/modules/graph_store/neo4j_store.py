from rag_workbench.core.interfaces import GraphStore
from rag_workbench.core.registry import register
from rag_workbench.core.types import Entity, GraphNode


@register("graph_store", "neo4j")
class Neo4jGraphStore(GraphStore):
    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "password",
        database: str = "neo4j",
    ):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self._driver = None

    def _get(self):
        if self._driver is None:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self._init_schema()
        return self._driver

    def _run(self, cypher, **params):
        with self._get().session(database=self.database) as s:
            return list(s.run(cypher, **params))

    def _init_schema(self):
        self._run("CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")

    def add_entities(self, entities):
        for e in entities:
            self._run(
                "MERGE (n:Entity {id:$id}) SET n.name=$name,n.type=$type,n.chunk_id=$cid",
                id=e.id,
                name=e.name,
                type=e.type,
                cid=e.chunk_id,
            )

    def add_relations(self, relations):
        for r in relations:
            self._run(
                "MATCH (a:Entity{id:$s}),(b:Entity{id:$t}) MERGE (a)-[rel:RELATION{type:$rt,chunk_id:$cid}]->(b) SET rel.weight=$w",
                s=r.source_entity_id,
                t=r.target_entity_id,
                rt=r.relation,
                cid=r.chunk_id,
                w=r.weight,
            )

    def search_entities(self, name, top_k=10):
        rows = self._run(
            "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower($name) RETURN e LIMIT $k",
            name=name,
            k=top_k,
        )
        return [
            Entity(
                id=r["e"]["id"],
                name=r["e"]["name"],
                type=r["e"]["type"],
                chunk_id=r["e"]["chunk_id"],
            )
            for r in rows
        ]

    def get_neighbors(self, entity_id, depth=1):
        rows = self._run(
            f"MATCH (s:Entity{{id:$eid}})-[*1..{depth}]-(n) WHERE n.id<>$eid RETURN DISTINCT n",
            eid=entity_id,
        )
        return [
            GraphNode(
                entity=Entity(
                    id=r["n"]["id"],
                    name=r["n"]["name"],
                    type=r["n"]["type"],
                    chunk_id=r["n"]["chunk_id"],
                )
            )
            for r in rows
        ]

    def get_chunk_entities(self, chunk_id):
        rows = self._run("MATCH (e:Entity{chunk_id:$cid}) RETURN e", cid=chunk_id)
        return [
            Entity(
                id=r["e"]["id"],
                name=r["e"]["name"],
                type=r["e"]["type"],
                chunk_id=r["e"]["chunk_id"],
            )
            for r in rows
        ]

    def delete_by_chunk(self, chunk_ids):
        self._run("MATCH (e:Entity) WHERE e.chunk_id IN $ids DETACH DELETE e", ids=chunk_ids)

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None
