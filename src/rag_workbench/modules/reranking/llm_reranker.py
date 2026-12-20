from rag_workbench.core.interfaces import LLMClient, Reranker
from rag_workbench.core.registry import register


@register("reranker", "llm")
class LLMReranker(Reranker):
    SYSTEM = "Score passage relevance 0-10. Respond with ONLY a number."

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def rerank(self, query: str, chunks: list, top_n: int) -> list:
        scored = []
        for c in chunks:
            try:
                raw = self.llm.complete(
                    "Query: " + query + "\nPassage: " + c.content[:500] + "\nScore:",
                    system=self.SYSTEM,
                ).strip()
                score = float("".join(ch for ch in raw if ch.isdigit() or ch == ".") or "0")
            except Exception:
                score = c.score
            c.score = score
            scored.append(c)
        return sorted(scored, key=lambda x: -x.score)[:top_n]
