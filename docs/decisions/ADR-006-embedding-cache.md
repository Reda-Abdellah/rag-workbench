# ADR-006 — SQLite Embedding Cache via Wrapper Pattern

**Status:** Accepted

`CachedEmbedder` wraps any Embedder with a SHA-256-keyed SQLite cache. Transparent to all other components. Eliminates redundant API calls on incremental re-indexing.
