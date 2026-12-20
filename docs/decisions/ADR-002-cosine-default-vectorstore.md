# ADR-002 — InMemoryCosineVectorStore as Default Dev Backend

**Status:** Accepted (amended in 0.6, see ADR-011)

An exact, in-memory cosine store is the default for development and CI: no service,
no Docker, only NumPy. Switching to Qdrant, Chroma or pgvector for production is a
one-line YAML change.
