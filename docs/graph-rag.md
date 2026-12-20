# GraphRAG

## Motivation

Standard RAG treats a corpus as a flat bag of chunks. It struggles with:

- **Multi-hop questions:** "Who founded the company that built GPT-4, and what did they previously work on?"
- **Entity-centric queries:** "List all projects associated with Anthropic."
- **Relationship queries:** "What is the connection between reinforcement learning and ChatGPT?"

GraphRAG addresses these by building a **knowledge graph** during indexing — nodes are entities, edges are relations — and traversing that graph at query time to find contextually connected chunks.

---

## Knowledge Graph Structure

```
[Entity: OpenAI, type=ORG]
        │
        ├─DEVELOPED──► [Entity: GPT-4, type=TECH]
        │                       │
        │               USED_IN─┘
        │                       ▼
        └─RELATED_TO──► [Entity: RAG, type=CONCEPT]
                                 │
                         USES───► [Entity: Vector DB, type=TECH]
```

Each entity node stores `{id, name, type, chunk_id}`. The `chunk_id` links back to the source chunk in `DocumentStore`, enabling full text retrieval after graph traversal.

---

## Entity Extractors

### RegexEntityExtractor (`type: regex`)

Zero dependencies. Detects:
- **Proper nouns** — capitalised multi-word phrases (`OpenAI`, `New York`)
- **Acronyms** — all-caps sequences (`RAG`, `LLM`, `API`)
- **Domain concepts** — curated regex for AI/ML terminology
- **Years** — 4-digit numbers

Adds co-occurrence edges (`RELATED_TO`) between all entities in the same chunk.

**When to use:** Dev, CI, corpora with consistent capitalisation conventions.

### LLMEntityExtractor (`type: llm`)

Sends each chunk to an LLM with a JSON-schema prompt. Returns typed entities and semantic relations:

```json
{
  "entities": [
    {"name": "OpenAI",  "type": "ORG"},
    {"name": "Sam Altman", "type": "PERSON"}
  ],
  "relations": [
    {"source": "Sam Altman", "target": "OpenAI", "relation": "CEO_OF"}
  ]
}
```

**When to use:** High-value corpora where relation quality matters. Costs 1 LLM call per chunk at index time.

### SpacyEntityExtractor (`type: spacy`)

Uses spaCy's NER pipeline. Supports 18+ entity types (PERSON, ORG, GPE, DATE, MONEY...). Run `python -m spacy download en_core_web_sm` to install the model.

**When to use:** Large corpora where LLM extraction cost is prohibitive but regex quality is insufficient.

---

## GraphStore Backends

### NetworkXGraphStore (`type: networkx`)

- In-memory DiGraph using [NetworkX](https://networkx.org)
- Optional JSON persistence via `persist_path`
- Zero infrastructure: `pip install networkx`
- Best for: single-node deployments, corpora up to ~100k entities

```yaml
graph_store:
  type: networkx
  persist_path: .rag_knowledge_graph.json
```

### Neo4jGraphStore (`type: neo4j`)

- Production graph database with ACID transactions
- Cypher queries, native HNSW (via APOC), horizontal scalability
- Requires a running Neo4j instance (Docker: `neo4j:5-community`)
- Best for: > 1M entities, multi-user deployments, complex graph analytics

```yaml
graph_store:
  type: neo4j
  uri: bolt://localhost:7687
  user: neo4j
  password: your_password
  database: neo4j
```

---

## Traversal Scoring

When traversing the graph, chunk scores decay with hop distance:

```
direct match  → score = 1.0
1 hop away    → score = 1 / (1+2) = 0.33
2 hops away   → score = 1 / (2+2) = 0.25
```

Multiple entity matches to the same chunk take the maximum score. The final ranked list is sorted by score before being passed to the reranker.

---

## When NOT to use GraphRAG

- **Unstructured free text** with few named entities (scores near 0)
- **Very short documents** — not enough entity density for useful edges
- **High-throughput, low-latency** APIs — graph traversal adds ~5–20ms per query (NetworkX); Neo4j adds network latency
- **Queries that are purely semantic** — dense retrieval will outperform

Combine GraphRAG with hybrid retrieval when you need both precision (graph) and semantic recall (dense).
