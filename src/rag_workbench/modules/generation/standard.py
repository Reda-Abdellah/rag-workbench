from rag_workbench.core.interfaces import Generator, LLMClient
from rag_workbench.core.registry import register
from rag_workbench.core.types import GenerationResult

_SYSTEM = (
    "You are a precise assistant. Answer using ONLY the provided context. "
    "If the context does not contain sufficient information, say "
    "'I don't know based on the provided documents.' "
    "Cite sources using their [N] number inline."
)


@register("generator", "standard")
class StandardGenerator(Generator):
    def __init__(self, llm: LLMClient, max_context_chunks: int = 5):
        self.llm = llm
        self.max_context_chunks = max_context_chunks

    def generate(self, query: str, context: list) -> GenerationResult:
        ctx = context[: self.max_context_chunks]
        ctx_text = "\n\n".join(
            f"[{i + 1}] (source: {c.source or c.id})\n{c.content}" for i, c in enumerate(ctx)
        )
        prompt = "Context:\n" + ctx_text + "\n\nQuestion: " + query + "\n\nAnswer:"
        answer = self.llm.complete(prompt, system=_SYSTEM)
        return GenerationResult(answer=answer, sources=ctx)
