# Retrieval Strategies

## Choosing a Retrieval Strategy

```
Is your corpus < 10k chunks and queries are keyword-based?
  └─ YES → BM25 or TF-IDF (phase1_keyword_search.yaml)

Are queries semantic / paraphrase-heavy?
  └─ YES → Dense or Hybrid
       ├─ No LLM budget → semantic_search.yaml
       └─ LLM available → standard_rag.yaml (hybrid + cross-encoder rerank)

Do you have multi-hop questions ("who founded X and what did they do at Y")?
  └─ YES → GraphRAG (phase5_graph_rag.yaml)
       └─ + LLM entity extraction → phase5_graph_rag_llm_extract.yaml

Are queries unpredictable and sometimes very complex?
  └─ YES → Agentic RAG (phase5_agentic_rag.yaml)

Maximum quality, no cost constraint?
  └─ YES → phase5_hybrid_graph_agentic.yaml (agentic + graph + CoT)
```

---

## BM25

**Best for:** Legal/medical text with precise terminology, code search, product catalogs, any domain where exact terms matter.

**Formula:**
```
BM25(q,d) = Σ IDF(qi) × f(qi,d)×(k1+1) / (f(qi,d) + k1×(1 - b + b×|d|/avgdl))
```
Parameters: `k1=1.5` (term saturation), `b=0.75` (length normalisation).

**Implementation:** Pure Python, no index serialisation, reindexes on first query if DocumentStore has changed.

---

## Dense (Semantic)

**Best for:** Conversational queries, paraphrases, cross-lingual retrieval, questions about concepts rather than exact names.

**Implementation:**
1. All chunk texts embedded at index time → stored in VectorStore
2. Query embedded at runtime → cosine similarity search
3. `top_k` nearest neighbours returned

**Cosine similarity:**
```
sim(a, b) = (a · b) / (‖a‖ × ‖b‖)
```

---

## Hybrid

**Best for:** Almost all production workloads. Combines BM25's keyword precision with dense retrieval's semantic recall.

**RRF Merge:**
```
score(d) = Σ_retriever  1 / (60 + rank_retriever(d))
```
The constant 60 prevents top-ranked results from dominating. Scores from different retrieval scales are normalised automatically.

**Tuning tips:**
- If keyword queries dominate → weight BM25 higher (lower k in its RRF term)
- If semantic queries dominate → weight dense higher
- Default (equal weight) works well for mixed corpora

---

## Graph Retrieval

**Best for:** Corpora with rich entity relationships — research papers, legal documents, knowledge bases, technical documentation.

**Indexing phase:**
```
Chunk ──► EntityExtractor ──► [Entity, Relation, ...]
                                      │
                                      ▼
                                 GraphStore
                                 (NetworkX / Neo4j)
```

**Query phase:**
```
query ──► EntityExtractor ──► [query_entities]
                                      │
                                      ▼
                           search_entities(name)  ← fuzzy name match
                                      │
                                      ▼
                           get_neighbors(depth=2)  ← graph traversal
                                      │
                                      ▼
                           collect chunk_ids + proximity scores
                                      │
                                      ▼
                           DocumentStore.get(chunk_ids)
```

**Depth parameter:**
- `depth=1` → direct neighbours only (fast, precise)
- `depth=2` → neighbours of neighbours (recommended)
- `depth=3+` → very broad, may include noise

**Entity extractor choice:**
- `regex` → fast, zero deps, catches proper nouns and domain acronyms
- `spacy` → higher NER quality, needs model download
- `llm` → richest relations (FOUNDED_BY, PART_OF etc.), costs one LLM call per chunk at index time

---

## Agentic Retrieval

**Best for:** Complex analytical questions, research queries, queries that benefit from iterative refinement.

**Loop flow:**
```
query
  │
  ▼
base_retriever.retrieve(query)  ← iteration 1
  │
  ▼
LLM: "Are these results sufficient?"
  ├─ YES → finish, return results
  └─ NO  → new_query = LLM.refine(query, results)
              │
              ▼
           base_retriever.retrieve(new_query)  ← iteration 2
              │
              ▼
           LLM: "Sufficient?"  ...
              │
              ▼ (max_iterations reached OR finish)
           RRF merge all iterations
```

**Tuning:**
| Parameter | Default | Effect |
|-----------|---------|--------|
| `max_iterations` | 3 | Cap on LLM calls per query |
| `min_results` | 3 | Stop early if ≥ N results found after iteration 1 |
| `base_retriever` | hybrid | Any retriever works as the inner loop |

**Cost model:** Each iteration costs 1 LLM call (short prompt) + 1 retriever call. With `max_iterations=3` and `gpt-4o-mini`, typical cost is $0.001–$0.005 per query.

---

## Multi-Query (QueryProcessor)

Not a retriever but a query expansion strategy. Generates N paraphrases of the original query, runs each through the retriever independently, merges results via RRF.

```
query: "What is RAG?"
  │
  ├─ "What is retrieval-augmented generation?"
  ├─ "How does RAG work?"
  └─ "Explain RAG in AI"
         │
         └─ 3× retrieve → RRF merge
```

Works with any retriever and is transparent to downstream components.

---

## HyDE (QueryProcessor)

**Hypothetical Document Embeddings.** The LLM generates a hypothetical answer to the query; that answer (not the query) is embedded and used for dense retrieval.

```
query: "What causes GPU memory errors?"
  │
  ▼
LLM: "GPU memory errors are typically caused by overclocking,
      insufficient cooling, or faulty VRAM modules..."
  │
  ▼
embed(hypothetical_answer) → dense search
```

HyDE works because a hypothetical answer's embedding is closer to real answer chunks than the query's embedding, especially for short queries.
