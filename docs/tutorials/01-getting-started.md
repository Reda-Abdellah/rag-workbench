# Getting Started

This tutorial walks you from a fresh checkout to a working RAG pipeline in under 10 minutes. No external services required for the first two steps.

## Prerequisites

- Python 3.10 or newer
- `git` and `pip`

---

## Step 1 — Install

Clone the project and install the minimal dependencies:

```bash
git clone https://github.com/Reda-Abdellah/rag-workbench.git
cd rag-workbench
pip install -e .            # core only (no embedding models)
```

To use local embedding models (recommended for production):

```bash
pip install -e ".[semantic]"
```

To install everything at once:

```bash
pip install -e ".[all]"
```

---

## Step 2 — Verify the install

Run the test suite. The whole suite should pass with no external services:

```bash
pytest tests/ -q
# 71 passed in 0.3s
```

---

## Step 3 — Prepare your documents

Create a folder with some text files:

```bash
mkdir my_docs

echo "Retrieval-Augmented Generation (RAG) combines a retrieval system with a
language model. The retriever fetches relevant passages from a document store.
The language model uses those passages to generate a grounded answer." > my_docs/rag_intro.txt

echo "BM25 is a probabilistic keyword ranking function. It scores documents
based on term frequency and inverse document frequency. It is robust, fast,
and requires no embeddings." > my_docs/bm25.txt

echo "Dense retrieval uses sentence embeddings to find semantically similar
passages. It handles synonyms and paraphrases that keyword search would miss." > my_docs/dense.txt
```

---

## Step 4 — Your first pipeline (no LLM, no embeddings)

This mode requires zero API keys and runs entirely offline.

```python
from rag_workbench.orchestrator.pipeline import from_config
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_config({
    "pipeline": "quickstart",
    "modules": {
        "ingestor":        {"type": "file"},
        "chunker":         {"type": "recursive", "chunk_size": 256, "overlap": 32},
        "embedder":        {"type": "mock", "dim": 16},
        "document_store":  {"type": "memory"},
        "query_processor": {"type": "identity"},
        "retriever":       {"type": "bm25"},
        "reranker":        {"type": "identity"},
        "generator":       {"type": "search_engine"},
    }
})

# Index your documents
stats = index_documents("my_docs/", pipeline)
print(stats)
# {'total_docs': 3, 'indexed': 3, 'skipped': 0, 'total_chunks': 6, ...}

# Ask a question
result = query_pipeline("What is BM25?", pipeline, top_k=5, top_n=3)
print(result.answer)
```

You will see ranked excerpts from your documents — no LLM needed.

---

## Step 5 — Switch to a YAML config

Save this as `my_config.yaml`:

```yaml
pipeline: quickstart
modules:
  ingestor:        {type: file}
  chunker:         {type: recursive, chunk_size: 256, overlap: 32}
  embedder:        {type: mock}
  document_store:  {type: memory}
  query_processor: {type: identity}
  retriever:       {type: bm25}
  reranker:        {type: identity}
  generator:       {type: search_engine}
```

Then load it in Python:

```python
from rag_workbench.orchestrator.pipeline import from_yaml
from rag_workbench.orchestrator.runner import index_documents, query_pipeline

pipeline = from_yaml("my_config.yaml")
index_documents("my_docs/", pipeline)
result = query_pipeline("What is dense retrieval?", pipeline)
print(result.answer)
```

All pre-built configs live in the `configs/` folder. Start with
`phase1_keyword_search.yaml` and work up from there.

---

## Step 6 — Add an LLM for real answers

Install the OpenAI client and set your key:

```bash
pip install openai
export OPENAI_API_KEY="sk-..."
```

Switch to `phase2_standard_rag.yaml`:

```python
pipeline = from_yaml("configs/phase2_standard_rag.yaml")
index_documents("my_docs/", pipeline, incremental=True)

result = query_pipeline("Explain how BM25 works", pipeline, top_k=20, top_n=5)
print(result.answer)
# "BM25 is a probabilistic ranking function [1] that scores documents based on
#  term frequency and inverse document frequency [1][2]..."
```

The answer now cites sources by [N] and is fully grounded in your documents.

---

## Next steps

| Goal | Where to look |
|------|--------------|
| Improve answer quality | `02-advanced-usage.md` — HyDE, multi-query, cross-encoder |
| Use a local LLM (Ollama) | `02-advanced-usage.md` — Scenario 2 |
| Build a knowledge graph | `02-advanced-usage.md` — Scenario 4 |
| All module options | `docs/configuration-guide.md` |
| Understand the internals | `docs/architecture.md` |
