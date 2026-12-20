# ADR-009 — Entity Extraction During Indexing, Not at Query Time

**Status:** Accepted

## Decision
Entities and relations are extracted per-chunk during `index_documents()`, not at query time. The graph is built incrementally alongside the document and vector stores.

## Why not at query time?
- Extraction is expensive (LLM or spaCy call per chunk)
- Results are deterministic given the chunk content
- Re-extraction on every query would be O(corpus) cost

## Consequences
- Graph is always consistent with the indexed corpus
- `delete_by_chunk()` keeps the graph in sync during re-indexing
- LLMEntityExtractor requires an LLM at index time, not query time
