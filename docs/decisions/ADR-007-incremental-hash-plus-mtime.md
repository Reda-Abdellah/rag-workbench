# ADR-007 — Incremental Indexer: Hash + mtime

**Status:** Accepted

mtime as fast pre-check; SHA-256 as confirmation. Together: reliable across git checkouts/rsync/NFS, fast for large unchanged corpora.
