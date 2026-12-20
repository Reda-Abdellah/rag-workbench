# rag-workbench

[![CI](https://github.com/Reda-Abdellah/rag-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/Reda-Abdellah/rag-workbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**A modular, config-driven RAG toolkit, with a reproducible benchmark that says which
retrieval setup is worth its cost.**

Every stage of a RAG pipeline (ingestion, chunking, embeddings, storage, retrieval,
reranking, generation, evaluation) sits behind a small interface and is picked in YAML.
Going from BM25 to hybrid search with a cross-encoder is a config change, and
[`bench/`](bench/) measures what that change buys in quality and latency.

## Results on BEIR SciFact

<!-- RESULTS:START -->
| System | nDCG@10 | Recall@10 | Recall@100 | Latency p50 (ms/query) |
|---|---:|---:|---:|---:|
| BM25 | 0.665 | 0.782 | 0.886 | 11.6 |
| Dense · e5-small, no prefixes | 0.669 | 0.805 | 0.922 | 48.4 |
| Dense · e5-small | 0.677 | 0.807 | 0.925 | 46.9 |
| Dense · e5-base | 0.694 | 0.807 | 0.939 | 41.9 |
| Dense · bge-m3 | 0.644 | 0.783 | 0.904 | 65.1 |
| Hybrid · BM25 + e5-base (RRF) | **0.704** | 0.831 | 0.952 | 81.3 |
| Hybrid + cross-encoder rerank | 0.696 | 0.828 | — | 342.5 |

BEIR SciFact test split, 300 queries over 5183 documents. Hardware: x86_64, NVIDIA GeForce RTX 4060 Laptop GPU, Python 3.12.3. Latency covers retrieval (and reranking) only, after a warm-up query; corpus embedding time is excluded.

![nDCG@10 per system](bench/results/scifact.svg)

What the numbers say:

- **Hybrid search wins.** BM25 + e5-base fused with reciprocal rank fusion reaches
  0.704 nDCG@10, ahead of either retriever alone, for about 81 ms per query.
- **BM25 is a serious baseline.** It scores 0.665, the figure published for BM25 in the
  BEIR paper, at 12 ms per query with no model at all.
- **An off-the-shelf reranker is not free quality.** The MS MARCO cross-encoder, trained on
  web search, lowers nDCG@10 on scientific claims (0.696 vs 0.704) and costs
  4× the latency. A reranker has to be measured on your own data before it earns a place.
- **Bigger is not automatically better.** bge-m3 (568M parameters) scores 0.644, below
  e5-small (118M) at 0.677.
- **Prompts matter for E5.** Adding the `query:` / `passage:` prefixes the model was trained
  with moves e5-small from 0.669 to 0.677.
<!-- RESULTS:END -->

## Measured, then fixed

Running that benchmark on 5,183 real documents exposed problems that unit tests on
three-document fixtures never could. Version 0.6 fixes them
([ADR-011](docs/decisions/ADR-011-indexed-bm25-and-vectorised-cosine.md)):

<!-- SPEED:START -->
| Operation (5,183 docs) | 0.5 (ms) | 0.6 (ms) | Speed-up |
|---|---:|---:|---:|
| BM25 query | 663 | 12.0 | ×55 |
| Cosine search (384-d) | 284 | 6.0 | ×47 |

Median over SciFact's 300 test queries (top-100), same laptop as above; expect some run-to-run noise.
<!-- SPEED:END -->

- **BM25** re-tokenised the whole corpus on every query; it now keeps an inverted index
  that is rebuilt only when the store changes. Its tokenizer also split accented words
  ("données" → "donn" + "es"); it is now Unicode-aware.
- **Cosine search** looped over vectors in pure Python; it is now one NumPy
  matrix-vector product.
- **Asymmetric embedders** (E5) never received their `query:` / `passage:` prompts;
  `Embedder.embed_query()` now separates the two paths.

Rankings for the first two are unchanged: regression tests check them against the
reference formulas.

## Quickstart

No API key and no model download: index this repository's own docs and search them.

```bash
pip install -e .
python examples/quickstart.py "why is Qdrant the default production store?"
```

```text
Indexed 22 docs into 90 chunks.

Q: why is Qdrant the default production store?

[1] docs/decisions/ADR-002-cosine-default-vectorstore.md  (score 12.90)
[2] docs/decisions/ADR-008-qdrant-default-production.md  (score 12.54)
[3] docs/setups/ollama-setup.md  (score 11.60)
```

A full RAG pipeline is one YAML file:

```yaml
pipeline: hybrid_rag
modules:
  ingestor:        {type: pymupdf4llm}                 # PDF → Markdown, tables kept
  chunker:         {type: heading_aware, max_chunk_size: 800}
  embedder:        {type: sentence-transformer, model_name: intfloat/multilingual-e5-base,
                    query_prefix: "query: ", passage_prefix: "passage: "}
  document_store:  {type: sqlite, path: .rag/docs.db}
  vector_store:    {type: qdrant, path: .qdrant_data}
  retriever:       {type: hybrid, sparse: {type: bm25}, dense: {type: dense}}
  reranker:        {type: cross_encoder}
  llm:             {type: ollama, model: llama3.1}
  generator:       {type: standard}
```

```python
from rag_workbench.orchestrator.pipeline import from_yaml
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_yaml("configs/phase2_ollama_rag.yaml")
index_documents("./my_docs", pipeline)          # incremental: unchanged files are skipped
result = query_pipeline("What is the refund policy?", pipeline)
print(result.answer, [s.source for s in result.sources])
```

## What's inside

| Stage | Implementations |
|---|---|
| Ingestion | plain files, SQL databases, PDF via pymupdf4llm (Markdown with tables) |
| Chunking | fixed, recursive, hierarchical (parent/child), heading-aware (section breadcrumbs) |
| Embedding | sentence-transformers, OpenAI, Ollama, on-disk cache wrapper |
| Storage | in-memory, SQLite, NumPy cosine, Chroma, Qdrant, pgvector |
| Query processing | identity, multi-query, HyDE |
| Retrieval | BM25, TF-IDF, dense, hybrid (RRF), knowledge-graph traversal, agentic loop |
| Reranking | cross-encoder, MMR, LLM-as-reranker |
| Generation | search-engine (no LLM), standard RAG, chain-of-thought with citations |
| Graph | entity extraction (regex, spaCy, LLM), NetworkX or Neo4j store |
| LLM clients | OpenAI, Anthropic, Ollama, deterministic mock |
| Evaluation | keyword overlap, RAGAS, DeepEval |

Sixteen ready-made pipelines live in [`configs/`](configs/), from keyword search with no
model at all to agentic GraphRAG.

## Design

- **Interface-first.** Each stage is an abstract class in
  [`core/interfaces.py`](src/rag_workbench/core/interfaces.py); implementations register
  themselves by name and the orchestrator builds a pipeline from config.
- **Dependencies stay optional.** Heavy libraries are imported inside the class that needs
  them, so `pip install -e .` gives a working keyword-search stack with NumPy and PyYAML only.
- **Incremental indexing.** Content hash plus mtime per source; changed files have their
  stale chunks removed from every store before re-indexing.
- **Tested without services.** The suite runs in about a second with mock LLMs and
  embedders; CI runs lint, format and tests on Python 3.10 and 3.12.
- **Decisions are written down.** Eleven ADRs in [`docs/decisions/`](docs/decisions/).

## Reproduce the benchmark

```bash
pip install -e ".[bench]"
python bench/scifact.py --quick     # BM25 + e5-small, a few minutes on CPU
python bench/scifact.py             # every system above (GPU recommended)
python bench/speed.py               # 0.5 vs 0.6 latency
```

SciFact (about 3 MB) is downloaded from the BEIR mirror on first run; models come from the
Hugging Face Hub. Raw numbers are written to `bench/results/`.

## Layout

```text
src/rag_workbench/
  core/            interfaces, data types, registry
  modules/         one package per stage, one file per implementation
  orchestrator/    config → pipeline, indexing and query runners, cache, incremental state
configs/           ready-made pipelines
bench/             SciFact benchmark, latency comparison, committed results
examples/          quickstart
app/               Streamlit debug UIs
docs/              concepts, guides, tutorials, ADRs
tests/             unit and integration tests
```

## License

MIT
