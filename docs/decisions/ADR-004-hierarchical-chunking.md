# ADR-004 — Hierarchical (Parent/Child) Chunking

**Status:** Accepted

Small child chunks (256 tokens) for precise retrieval; large parent chunks (1024 tokens) for rich generation context. Linked by `parent_id`. Best-of-both at ~5x chunk overhead.
