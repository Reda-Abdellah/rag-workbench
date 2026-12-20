# ADR-010 — Agentic Retriever as a Retriever Wrapper

**Status:** Accepted

## Decision
`AgenticRetriever` implements the `Retriever` ABC and wraps any base retriever. The LLM agent loop is entirely internal — the orchestrator sees a standard retriever.

## Loop design
1. Retrieve with current query
2. LLM evaluates quality via JSON decision: `{action: search|finish}`
3. If `search`: refine query and repeat (up to `max_iterations`)
4. If `finish` or max reached: RRF-merge all iteration results and return

## Consequences
- Works with any base retriever (BM25, dense, hybrid)
- Composable: wrap a HybridRetriever inside AgenticRetriever
- max_iterations bounds cost; MockLLMClient makes it fully testable
- Query cache in runner still works — outer interface unchanged
