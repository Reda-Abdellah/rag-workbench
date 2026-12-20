# Core Concepts

## What is RAG?

**Retrieval-Augmented Generation (RAG)** is a pattern that grounds LLM responses in a specific document corpus. Instead of relying on parametric knowledge baked into model weights, RAG retrieves relevant passages at query time and feeds them as context to the LLM.

```
Without RAG:  query ──► LLM ──► answer (from training data, possibly hallucinated)
With RAG:     query ──► retrieve docs ──► LLM(query + docs) ──► grounded answer
```

**Benefits:**
- Answers stay current without retraining
- Citations are traceable to source documents
- Works on private/proprietary corpora the LLM never saw
- Hallucination rate drops significantly with good retrieval

**Limits:**
- Quality is bounded by retrieval quality — garbage in, garbage out
- LLM context window limits how many chunks can be included
- Conflicting information across documents requires careful handling

---

## Chunking

LLMs have finite context windows. Documents must be split into **chunks** — smaller units that fit alongside the query and answer in the context window.

### Fixed-size chunking
Split every N characters with M-character overlap. Fast, predictable, ignores content boundaries.

```
"The quick brown fox jumps..." (N=20, overlap=5)
 ├─ "The quick brown fox"
 ├─ "n fox jumps over th"
 └─ "r the lazy dog"
```

### Recursive chunking
Try to split on `

`, then `
`, then `. `, then ` `. Preserves semantic boundaries (paragraphs, sentences) when possible.

### Hierarchical chunking *(recommended for RAG)*
Two levels: **parent chunks** (large, ~1024 tokens) for LLM context richness, **child chunks** (small, ~256 tokens) for precise retrieval. Child chunks store a `parent_id`; after retrieval, parent content is fetched for generation.

```
[Parent: full paragraph ~1024 tokens]
 ├─ [Child: sentence 1 ~256 tokens]  ← embedded + retrieved
 ├─ [Child: sentence 2 ~256 tokens]  ← embedded + retrieved
 └─ [Child: sentence 3 ~256 tokens]  ← embedded + retrieved
           ↑
    retrieve here          ↑
                     generate from parent
```

**Overlap:** A sliding window of repeated tokens between consecutive chunks prevents answers that fall at a boundary from being missed.

---

## Embeddings

An **embedding** is a dense vector (e.g. 768 floats) that encodes semantic meaning. Texts with similar meanings cluster nearby in vector space.

```
"dog"     → [0.82, 0.11, ...]
"puppy"   → [0.79, 0.14, ...]   ← close (similar meaning)
"quantum" → [0.03, 0.91, ...]   ← far (different meaning)
```

**Embedding models used:**
- `BAAI/bge-m3` — multilingual, 768-dim, strong performance, free
- `text-embedding-3-small` — OpenAI API, 1536-dim, fast
- `MockEmbedder` — random vectors for tests (zero deps)

Embeddings are computed once at index time and cached. At query time, only the query string is embedded.

---

## Retrieval Methods

### BM25 (keyword)
Probabilistic ranking based on term frequency and inverse document frequency. Fast, no embeddings needed, great for exact-match queries. Misses synonyms.

### TF-IDF (keyword)
Classic vector space model. Similar strengths/weaknesses to BM25. Simpler implementation.

### Dense retrieval (semantic)
Embed query → nearest-neighbor search in vector store. Handles synonyms and paraphrases well. Misses rare terms and exact IDs.

### Hybrid retrieval *(default recommendation)*
Run BM25 and dense in parallel, merge with **Reciprocal Rank Fusion (RRF)**. Captures both keyword precision and semantic recall.

```
RRF score = Σ  1 / (k + rank_i)   where k=60 (constant)
```

### Graph retrieval
Extract named entities from query → search knowledge graph → traverse neighbors to depth N → collect chunk IDs → fetch from DocumentStore. Excels at multi-hop questions ("What did the founder of X work on at Y?").

### Agentic retrieval
LLM-in-the-loop iterative refinement. The LLM evaluates result quality and proposes refined queries until satisfied or iteration limit reached. Results from all iterations are RRF-merged.

---

## Reranking

Initial retrieval (`top_k=50`) prioritises recall. Reranking narrows to `top_n=5` for precision before generation.

| Reranker | Method | Cost |
|----------|--------|------|
| `identity` | Keep original order, truncate | Free |
| `mmr` | Maximal Marginal Relevance — balance relevance + diversity | Free |
| `cross_encoder` | Cross-encoder model scores each (query, chunk) pair | Local model |
| `llm` | LLM scores each passage 0–10 | API call × N |

**MMR** is the default for GraphRAG (diverse entity coverage). **Cross-encoder** is the default for standard RAG (highest precision).

---

## Generation Modes

| Mode | When to use |
|------|------------|
| `search_engine` | No LLM available; returns ranked excerpts with scores |
| `standard` | Production RAG; instructs LLM to cite sources with [N] |
| `chain_of_thought` | Complex multi-step questions; prompts step-by-step reasoning |

---

## Evaluation Metrics

| Metric | What it measures | Tool |
|--------|-----------------|------|
| `answer_relevance` | Does the answer address the query? | Simple heuristic |
| `faithfulness` | Is the answer grounded in the retrieved context? | RAGAS |
| `context_precision` | Are retrieved chunks actually relevant? | RAGAS |
| `context_recall` | Were all relevant chunks retrieved? | RAGAS |
| `hallucination_score` | Does the answer contradict the context? | DeepEval |
