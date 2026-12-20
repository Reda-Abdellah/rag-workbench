from rag_workbench.core.interfaces import Generator
from rag_workbench.core.registry import register
from rag_workbench.core.types import GenerationResult


@register("generator", "search_engine")
class SearchEngineGenerator(Generator):
    def __init__(self, max_results: int = 10):
        self.max_results = max_results

    def generate(self, query: str, context: list) -> GenerationResult:
        top = context[: self.max_results]
        lines = []
        for i, c in enumerate(top):
            preview = c.content[:300].strip()
            if len(c.content) > 300:
                preview += "..."
            src = c.source or c.id
            lines.append(f"[{i + 1}] score={c.score:.4f} | {src}\n    {preview}")
        answer = (
            "Top " + str(len(top)) + " results for: " + repr(query) + "\n\n" + "\n\n".join(lines)
        )
        return GenerationResult(answer=answer, sources=top)
