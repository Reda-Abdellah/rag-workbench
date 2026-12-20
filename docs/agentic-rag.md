# Agentic RAG

## What Makes RAG "Agentic"?

Standard RAG runs a fixed linear pipeline: query → retrieve → rerank → generate. It has no ability to observe the quality of retrieved results and adapt.

**Agentic RAG** introduces a feedback loop: the LLM acts as a retrieval **agent** that:
1. Observes what was retrieved
2. Decides if it is sufficient
3. If not, formulates a better query and tries again
4. Merges all iterations and returns the best combined result

The `AgenticRetriever` is still a `Retriever` — it satisfies the same interface as BM25 or dense retrieval. The agentic logic is fully encapsulated.

---

## Decision Protocol

The LLM receives this prompt on each iteration:

```
Original query: {query}
Retrieved {n} results. Top result preview:
{preview of top result, max 300 chars}

Are these results sufficient? If not, provide a refined search query.
```

System message:
```
You are a retrieval agent. Respond with JSON only.
To search: {"action": "search", "query": "<refined query>"}
To finish: {"action": "finish", "reason": "<why sufficient>"}
```

The protocol is stateless — each iteration sends a fresh prompt. This keeps prompts short and cost predictable.

---

## RRF Merge Across Iterations

Results from all iterations are merged via **Reciprocal Rank Fusion**:

```python
score(doc) = Σ_iterations  1 / (60 + rank_in_iteration)
```

This means:
- A document retrieved in iteration 1 **and** iteration 2 gets a boosted score
- A document only found after query refinement still appears if ranked well
- Duplicates across iterations are automatically deduplicated

---

## Stopping Conditions

The loop stops when any of these is true:
1. LLM responds `{"action": "finish"}`
2. `max_iterations` is reached (default: 3)
3. The LLM proposes the same query as the current one
4. The LLM response is not valid JSON

Condition 4 ensures robustness — a misbehaving LLM degrades gracefully to single-iteration retrieval.

---

## Base Retriever Choice

`AgenticRetriever` wraps any `Retriever`. Recommended bases:

| Base | Notes |
|------|-------|
| `hybrid` | Best default — BM25 + dense covers keyword + semantic |
| `dense` | Pure semantic — good when queries are always natural language |
| `bm25` | Fast, cheap — good when corpus is keyword-searchable |
| `graph` | Powerful for entity-heavy corpora + agentic query refinement |

Nesting agentic inside hybrid inside agentic is technically valid but not recommended (unpredictable loop depth).

---

## Cost Estimation

With `gpt-4o-mini` (April 2026 pricing):

| Scenario | LLM calls | Est. cost/query |
|----------|-----------|-----------------|
| Finishes on iteration 1 | 1 | ~$0.0003 |
| Refines once | 2 | ~$0.0006 |
| Max iterations (3) | 3 | ~$0.001 |

Token counts are low per iteration (< 500 tokens input) because only the top result preview is sent, not all retrieved chunks.

---

## Testing with MockLLMClient

The `MockLLMClient` enables deterministic testing without any API calls:

```python
# Always finish immediately
llm = MockLLMClient(response='{"action": "finish", "reason": "good"}')

# Simulate one refinement
responses = iter([
    '{"action": "search", "query": "more specific query"}',
    '{"action": "finish", "reason": "sufficient"}',
])
llm = MockLLMClient()
llm.complete = lambda p, system="": next(responses)
```

The whole test suite runs with MockLLMClient — zero API budget required for CI.
