from __future__ import annotations

import json

from rag_workbench.core.interfaces import LLMClient, Retriever
from rag_workbench.core.registry import register

_SYSTEM = (
    "You are a retrieval agent. Decide if retrieved results are sufficient. "
    "Respond with JSON only. "
    'To search: {"action":"search","query":"<refined query>"}  '
    'To finish: {"action":"finish","reason":"<why sufficient>"}'
)


@register("retriever", "agentic")
class AgenticRetriever(Retriever):
    def __init__(
        self,
        base_retriever: Retriever,
        llm: LLMClient,
        max_iterations: int = 3,
        min_results: int = 3,
    ):
        self.base_retriever = base_retriever
        self.llm = llm
        self.max_iterations = max_iterations
        self.min_results = min_results

    def retrieve(self, query: str, top_k: int = 10) -> list:
        all_results: list = []
        current_query = query

        for iteration in range(self.max_iterations):
            results = self.base_retriever.retrieve(current_query, top_k=top_k)
            all_results.append(results)

            if len(results) >= self.min_results and iteration > 0:
                break

            preview = results[0].content[:300] if results else "No results."
            prompt = (
                "Original query: " + query + "\n"
                "Retrieved " + str(len(results)) + " results. Top preview:\n" + preview + "\n"
                "Sufficient? If not, refine the query."
            )
            try:
                raw = self.llm.complete(prompt, system=_SYSTEM).strip()
                if raw.startswith("```"):
                    raw = "\n".join(raw.split("\n")[1:]).rstrip("` \n")
                decision = json.loads(raw)
            except Exception:
                break

            if decision.get("action") == "finish":
                break
            elif decision.get("action") == "search":
                new_q = decision.get("query", "").strip()
                if new_q and new_q != current_query:
                    current_query = new_q
                else:
                    break
            else:
                break

        return self._rrf_merge(all_results, top_k=top_k)

    @staticmethod
    def _rrf_merge(result_lists, k=60, top_k=10):
        scores: dict = {}
        index: dict = {}
        for results in result_lists:
            for rank, r in enumerate(results):
                scores[r.id] = scores.get(r.id, 0) + 1.0 / (k + rank + 1)
                index[r.id] = r
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        out = []
        for id_, score in ranked:
            c = index[id_]
            c.score = score
            c.retrieval_method = "agentic"
            out.append(c)
        return out
