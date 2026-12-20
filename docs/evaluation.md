# Evaluation

## Why Evaluation Matters

RAG quality degrades silently. A retriever change that improves one query class may harm another. Systematic evaluation catches regressions before production.

The three dimensions to evaluate independently:

```
Retrieval quality     → are the right chunks retrieved?
Generation quality    → does the answer faithfully use those chunks?
End-to-end quality    → does the user get a correct, grounded answer?
```

---

## Evaluator Implementations

### SimpleEvaluator (`type: simple`)

Heuristic-based, zero external dependencies, runs in CI.

| Metric | Method |
|--------|--------|
| `answer_length` | Character count of answer |
| `source_count` | Number of sources cited |
| `has_answer` | True if answer is non-empty |
| `avg_retrieval_score` | Mean score of retrieved chunks |

Results are attached to `GenerationResult.metadata["evaluation"]`.

### RAGASEvaluator (`type: ragas`)

Uses the [RAGAS](https://docs.ragas.io) framework. Requires `pip install ragas datasets`.

| Metric | Range | What it measures |
|--------|-------|-----------------|
| `faithfulness` | 0–1 | Claims in answer supported by context |
| `answer_relevancy` | 0–1 | Answer addresses the question |
| `context_precision` | 0–1 | Retrieved chunks are relevant |
| `context_recall` | 0–1 | All relevant info was retrieved |

Requires ground-truth answers for `context_recall`.

### DeepEvalEvaluator (`type: deepeval`)

Uses [DeepEval](https://docs.confident-ai.com). Requires `pip install deepeval`.

Adds `hallucination_score` — measures how much the answer contradicts the context, using an LLM judge.

---

## Evaluation Patterns

### Online evaluation (per query)

```python
result = query_pipeline(
    "What is RAG?", pipeline,
    top_k=20, top_n=5,
    evaluate=True   # runs evaluator automatically
)
print(result.metadata.get("evaluation"))
```

### Batch evaluation (test set)

```python
from rag_workbench.orchestrator.runner import query_pipeline

test_set = [
    {"query": "What is RAG?",         "expected": "Retrieval-Augmented Generation..."},
    {"query": "What is BM25?",        "expected": "A probabilistic ranking function..."},
    {"query": "Name a vector store.", "expected": "Qdrant, Chroma, or pgvector..."},
]

results = []
for item in test_set:
    r = query_pipeline(item["query"], pipeline, evaluate=True)
    results.append({
        "query":    item["query"],
        "answer":   r.answer,
        "metrics":  r.metadata.get("evaluation", {}),
        "sources":  len(r.sources),
    })
```

### Pipeline comparison

Run the same test set against multiple pipeline configs and compare metric distributions:

```python
for config_path in ["configs/phase2_standard_rag.yaml",
                    "configs/phase5_graph_rag.yaml",
                    "configs/phase5_agentic_rag.yaml"]:
    pipeline = from_yaml(config_path)
    # index once, query with each pipeline
    # collect metrics per pipeline
```

For a reproducible retrieval benchmark, see `bench/scifact.py`.

---

## Common Failure Modes

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Low faithfulness | Generator ignores context | Add "cite [N]" instruction; use chain_of_thought |
| Low context_precision | Too many chunks, low relevance | Reduce `top_k`; improve reranker |
| Low context_recall | Relevant chunks missing | Increase `top_k`; improve chunker/embedder |
| Answer = "I don't know" | Retrieval failed | Check embedder; try BM25 fallback |
| Slow queries | Cross-encoder on large top_k | Reduce `top_k`; use MMR instead |
| Graph returns 0 results | No entity match | Use LLM extractor; check entity type coverage |
