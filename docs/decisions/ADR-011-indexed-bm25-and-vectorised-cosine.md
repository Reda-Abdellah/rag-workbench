# ADR-011 — Indexed BM25, vectorised cosine search, query/passage prompts

**Status:** Accepted (0.6)

## Context

Running the SciFact benchmark (5,183 documents) exposed three defects that unit tests
on three-document fixtures could not:

1. `BM25Retriever` re-tokenised the whole corpus and recomputed document frequencies on
   every query, and its `[a-z0-9]+` tokenizer split accented words ("données" became
   "donn" + "es").
2. `InMemoryCosineVectorStore` scored every vector with a pure-Python loop.
3. `DenseRetriever` embedded queries through the passage path, so asymmetric models such
   as E5 never received their `query:` / `passage:` prompts.

## Decision

- BM25 keeps an inverted index, rebuilt only when the store's (id, content) signature
  changes; a query walks the postings of its own terms. Tokens are Unicode `\w+`.
- The cosine store keeps an L2-normalised NumPy matrix, rebuilt lazily after writes;
  a query is one matrix-vector product and an `argpartition`.
- `Embedder` gains a non-abstract `embed_query()` that defaults to `embed([text])[0]`;
  `SentenceTransformerEmbedder` takes `query_prefix` / `passage_prefix`.

## Consequences

Rankings are unchanged for the first two (regression tests compare against the reference
formulas); latency drops by orders of magnitude (`bench/speed.py`). The prompt fix changes
dense rankings on purpose and is measured in `bench/scifact.py` (e5-small with vs without
prefixes). NumPy becomes a core dependency.
