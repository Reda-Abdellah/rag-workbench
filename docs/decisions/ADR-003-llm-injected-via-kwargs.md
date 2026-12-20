# ADR-003 — LLM Client Injected via Constructor Kwargs

**Status:** Accepted

The pipeline assembler builds the LLM once and injects it into dependents via `inspect.signature`-filtered kwargs. Modules that don't need an LLM simply don't declare it. No globals, no singletons.
