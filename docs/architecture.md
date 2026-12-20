# System Architecture

## Overview

The RAG system is built around a single design principle: **every component is an ABC, every dependency is injected, nothing is hardcoded.** The orchestrator assembles any pipeline from YAML without touching source code.

```
┌─────────────────────────────────────────────────────────────────┐
│                        QUERY PIPELINE                           │
│                                                                 │
│  query ──► QueryProcessor ──► [q1, q2, q3]                     │
│                                    │                            │
│                              (per query)                        │
│                                    ▼                            │
│                              Retriever ◄── VectorStore          │
│                                    │      DocumentStore         │
│                                    │      GraphStore            │
│                                    ▼                            │
│                     RRF merge (if multi-query)                  │
│                                    │                            │
│                                    ▼                            │
│                               Reranker                          │
│                                    │                            │
│                                    ▼                            │
│                              Generator ◄── LLMClient            │
│                                    │                            │
│                                    ▼                            │
│                          GenerationResult                       │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                        INDEX PIPELINE                           │
│                                                                 │
│  source ──► Ingestor ──► [Document]                             │
│                               │                                 │
│                               ▼                                 │
│                           Chunker ──► [Chunk]                   │
│                               │                                 │
│                     ┌─────────┴─────────┐                       │
│                     ▼                   ▼                       │
│                  Embedder         EntityExtractor               │
│                     │                   │                       │
│          ┌──────────┤         ┌─────────┤                       │
│          ▼          ▼         ▼         ▼                       │
│    DocumentStore VectorStore GraphStore relations               │
└─────────────────────────────────────────────────────────────────┘
```

## Layer Breakdown

### Core Layer (`core/`)

| File | Purpose |
|------|---------|
| `types.py` | Dataclasses: `Document`, `Chunk`, `RetrievedChunk`, `GenerationResult`, `Entity`, `Relation`, `GraphNode` |
| `interfaces.py` | ABCs for every module type (13 ABCs total) |
| `registry.py` | Global `{module_type: {name: class}}` registry; populated via `@register` decorator |

Nothing in `core/` imports from `modules/` — the dependency arrow only points inward.

### Module Layer (`modules/`)

Each subdirectory owns one ABC from `interfaces.py`. Modules register themselves on import via `@register("module_type", "name")`. The orchestrator imports all modules at startup; no module knows about any other module.

### Orchestrator Layer (`orchestrator/`)

| File | Purpose |
|------|---------|
| `pipeline.py` | `Pipeline` dataclass + `from_config(dict)` + `from_yaml(path)` — assembles any combination |
| `runner.py` | `index_documents()` + `query_pipeline()` — the only two functions users call |
| `incremental.py` | SQLite-backed hash+mtime tracker for skip-unchanged-files indexing |
| `cache.py` | SQLite-backed query result cache keyed by `(pipeline_id, query_hash)` |

### Data Flow Detail

**Indexing:**
1. `Ingestor.ingest(source)` → `list[Document]` (file bytes → structured docs)
2. `Chunker.chunk(doc)` → `list[Chunk]` (split into retrieval units)
3. `Embedder.embed(texts)` → `list[list[float]]` (dense vectors)
4. `DocumentStore.upsert(chunks)` — full text + metadata
5. `VectorStore.upsert(chunks)` — vectors only (child chunks for hierarchical)
6. `EntityExtractor.extract(chunk)` → `(entities, relations)` per chunk
7. `GraphStore.add_entities / add_relations` — builds knowledge graph

**Querying:**
1. `QueryProcessor.process(query)` → `list[str]` (1 or N query variants)
2. `Retriever.retrieve(query, top_k)` per variant, then RRF merge
3. `Reranker.rerank(query, candidates, top_n)` → reordered short list
4. `Generator.generate(query, context)` → `GenerationResult`
5. `Evaluator.evaluate(query, result)` → metrics dict (optional)

## Extension Points

To add a new module type:
1. Add an ABC to `core/interfaces.py`
2. Add the field to `Pipeline` in `orchestrator/pipeline.py`
3. Add the build/inject logic in `from_config()`
4. Write implementations in `modules/<new_type>/`

No existing code changes when adding new module types.
