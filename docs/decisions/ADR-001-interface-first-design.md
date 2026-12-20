# ADR-001 — Interface-First Design

**Status:** Accepted

Every module is an ABC in `core/interfaces.py` before any implementation. The orchestrator depends only on ABCs — never concrete classes. Swap any implementation with a one-line YAML change.
