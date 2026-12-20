# ADR-005 — Multi-Query RRF Fusion in the Runner

**Status:** Accepted

QueryProcessor returns N query strings. The runner calls the retriever once per string and merges via RRF. The Retriever interface stays `retrieve(query, top_k) -> list[RetrievedChunk]` — simple and composable.
