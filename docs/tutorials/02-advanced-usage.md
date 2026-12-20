# Advanced Usage

This tutorial covers five real-world scenarios. Each builds on the Getting Started tutorial.

---

## Scenario 1 — Hybrid retrieval + Cross-Encoder reranking

The default BM25-only retriever misses semantic matches. Hybrid retrieval
combines BM25 with dense embeddings. A cross-encoder reranker then picks the
best 5 from the top 20 candidates.

**Install:**
```bash
pip install -e ".[semantic]"
```

**Config:**
```python
from rag_workbench.orchestrator.pipeline import from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_config({
    "pipeline": "hybrid",
    "modules": {
        "ingestor":       {"type": "file"},
        "chunker":        {"type": "hierarchical",
                           "parent_size": 1024, "child_size": 256, "overlap": 32},
        "embedder":       {"type": "sentence-transformer",
                           "model_name": "BAAI/bge-m3"},
        "document_store": {"type": "sqlite", "path": ".rag.db"},
        "vector_store":   {"type": "cosine"},
        "llm":            {"type": "openai", "model": "gpt-4o-mini", "api_key": ""},
        "query_processor":{"type": "identity"},
        "retriever":      {"type": "hybrid",
                           "sparse": {"type": "bm25"},
                           "dense":  {"type": "dense"}},
        "reranker":       {"type": "cross_encoder"},
        "generator":      {"type": "standard", "max_context_chunks": 5},
    }
})

index_documents("my_docs/", pipeline, incremental=True)
result = query_pipeline("How does keyword search differ from semantic search?",
                         pipeline, top_k=20, top_n=5)
print(result.answer)
```

**Why hierarchical chunking here?** Child chunks (256 tokens) are embedded
for precise retrieval. The runner then fetches the larger parent chunk
(1024 tokens) for richer generation context.

**Re-indexing tip:** `incremental=True` skips unchanged files:

```python
stats = index_documents("my_docs/", pipeline, incremental=True)
print(f"Indexed: {stats['indexed']}, Skipped: {stats['skipped']}")
```

---

## Scenario 2 — Run fully offline with Ollama

No OpenAI account needed. [Ollama](https://ollama.com) runs LLMs locally.

**Install Ollama and pull a model:**
```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3        # ~4 GB download
ollama serve              # keep this running in a separate terminal
```

**Python:**
```python
from rag_workbench.orchestrator.pipeline import from_yaml
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_yaml("configs/phase2_ollama_rag.yaml")
index_documents("my_docs/", pipeline, incremental=True)
result = query_pipeline("What is RAG?", pipeline)
print(result.answer)
```

The `phase2_ollama_rag.yaml` config points to `http://localhost:11434`.
Swap `model: llama3` for any model you have pulled (`mistral`, `phi3`, etc.).

---

## Scenario 3 — Better queries with HyDE and Multi-Query

### HyDE (Hypothetical Document Embeddings)

Short queries produce weak embeddings. HyDE asks the LLM to write a
hypothetical answer first, then embeds that instead of the raw query.

```yaml
# in your config
query_processor: {type: hyde}
```

The query `"What is BM25?"` becomes:

> *"BM25 is a probabilistic ranking function based on term frequency and
> inverse document frequency. It is widely used in information retrieval..."*

That hypothetical answer embeds much closer to real answer chunks in vector
space, improving recall especially for short or ambiguous queries.

### Multi-Query

Generates N paraphrases, retrieves for each independently, then merges all
results via RRF (Reciprocal Rank Fusion):

```yaml
query_processor:
  type: multi_query
  n: 3
```

`"What is RAG?"` expands to four queries:
1. `"What is RAG?"` — always included
2. `"How does retrieval-augmented generation work?"`
3. `"Explain the RAG pattern in AI"`
4. `"What does RAG stand for in machine learning?"`

Chunks that rank well across multiple queries receive a boosted RRF score.

**Tip:** Use HyDE for short factoid queries. Use multi-query for broad
analytical questions. Avoid combining both — the extra LLM calls multiply.

---

## Scenario 4 — GraphRAG for entity-rich documents

Best for: research papers, legal documents, knowledge bases, technical
documentation with many named entities and relationships.

**Install:**
```bash
pip install networkx
```

**Index with graph building:**
```python
from rag_workbench.orchestrator.pipeline import from_yaml
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_yaml("configs/phase5_graph_rag.yaml")

stats = index_documents(
    "my_docs/",
    pipeline,
    incremental=True,
    build_graph=True      # enables entity extraction + graph building
)

print(f"Chunks:    {stats['total_chunks']}")
print(f"Entities:  {stats['total_entities']}")
print(f"Relations: {stats['total_relations']}")
```

**Query:**
```python
result = query_pipeline(
    "What is the relationship between BM25 and dense retrieval?",
    pipeline, top_k=10, top_n=5
)
print(result.answer)
```

The graph retriever finds entity nodes for `BM25` and `dense retrieval`,
traverses their neighbours to depth 2, and surfaces all connected chunks —
even ones that do not explicitly mention both terms together.

**Upgrade extraction quality:**

For richer semantic relations (`FOUNDED_BY`, `PART_OF`, `INTRODUCED_IN`),
switch to the LLM extractor. This costs one LLM call per chunk at index time
but produces far better relation types:

```yaml
entity_extractor: {type: llm}
```

Or use spaCy for 18-class NER without API calls:

```bash
pip install spacy
python -m spacy download en_core_web_sm
```

```yaml
entity_extractor: {type: spacy, model: en_core_web_sm}
```

---

## Scenario 5 — Agentic retrieval for complex questions

When queries are unpredictable or complex, the agentic loop lets the LLM
refine its own search strategy across multiple iterations.

```python
from rag_workbench.orchestrator.pipeline import from_yaml
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_yaml("configs/phase5_agentic_rag.yaml")
index_documents("my_docs/", pipeline, incremental=True)

result = query_pipeline(
    "Compare keyword-based and semantic retrieval and explain when to use each",
    pipeline, top_k=15, top_n=5
)
print(result.answer)

# Inspect which retrieval method was used
for s in result.sources:
    print(f"  [{s.score:.3f}] {s.source}  (method={s.retrieval_method})")
```

**What happens under the hood:**
1. Iteration 1 retrieves for the original query
2. LLM evaluates and decides: `{"action": "search", "query": "BM25 vs embeddings comparison"}`
3. Iteration 2 retrieves for the refined query
4. LLM evaluates and decides: `{"action": "finish", "reason": "sufficient coverage"}`
5. Both iterations are RRF-merged — the best chunks from both searches surface

**Tune cost vs quality:**
```yaml
retriever:
  type: agentic
  max_iterations: 2     # lower = cheaper
  min_results: 5        # stop early if >= 5 results found after iteration 1
```

---

## Bonus — Using the query cache

For repeated queries (chatbots, dashboards), enable the cache to skip LLM
calls entirely on duplicate questions:

```python
from rag_workbench.orchestrator.cache import QueryCache
from rag_workbench.orchestrator.runner import query_pipeline

cache = QueryCache(pipeline_id="my_pipeline", cache_path=".rag_cache.db")

result = query_pipeline(
    "What is RAG?", pipeline,
    use_cache=True,
    cache=cache
)
# First call  → runs full pipeline, stores result
# Second call → returns cached result instantly, no LLM call
```

The cache is keyed by `(pipeline_id, sha256(query))`. Changing the pipeline
name invalidates all its cached entries.

---

## Bonus — Inspect sources and evaluate quality

```python
result = query_pipeline("What is BM25?", pipeline,
                         top_k=20, top_n=5, evaluate=True)

# Full answer
print(result.answer)

# Sources used for generation
print("\nSources:")
for i, s in enumerate(result.sources):
    print(f"  [{i+1}] score={s.score:.4f} | {s.source}")
    print(f"       {s.content[:120]}...")

# Evaluation metrics
metrics = result.metadata.get("evaluation", {})
print("\nMetrics:", metrics)
# {'has_answer': True, 'source_count': 5, 'avg_retrieval_score': 0.81}
```

---

## Configuration quick-reference

| Scenario | Config file |
|----------|------------|
| Offline keyword search, no API key | `phase1_keyword_search.yaml` |
| Semantic search, no LLM | `phase2_semantic_search.yaml` |
| Standard RAG with OpenAI | `phase2_standard_rag.yaml` |
| Standard RAG with local Ollama | `phase2_ollama_rag.yaml` |
| Production with Qdrant vector store | `phase4_qdrant_rag.yaml` |
| GraphRAG (regex entity extraction) | `phase5_graph_rag.yaml` |
| GraphRAG (LLM entity extraction) | `phase5_graph_rag_llm_extract.yaml` |
| Agentic retrieval | `phase5_agentic_rag.yaml` |
| Maximum quality (all features) | `phase5_hybrid_graph_agentic.yaml` |
