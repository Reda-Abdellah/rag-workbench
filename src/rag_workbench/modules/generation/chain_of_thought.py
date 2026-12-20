from rag_workbench.core.interfaces import Generator, LLMClient
from rag_workbench.core.registry import register
from rag_workbench.core.types import GenerationResult

_SYSTEM = (
    "You are a precise assistant. Reason step by step before answering. "
    "Use ONLY the provided context. Cite sources by [N] number."
)


@register("generator", "chain_of_thought")
class ChainOfThoughtGenerator(Generator):
    def __init__(self, llm: LLMClient, max_context_chunks: int = 5):
        self.llm = llm
        self.max_context_chunks = max_context_chunks

    def generate(self, query: str, context: list) -> GenerationResult:
        ctx = context[: self.max_context_chunks]
        ctx_text = "\n\n".join(f"[{i + 1}] {c.content}" for i, c in enumerate(ctx))
        prompt = (
            "Context:\n" + ctx_text + "\n\nQuestion: " + query + "\n\nLet's think step by step:\n"
        )
        answer = self.llm.complete(prompt, system=_SYSTEM)
        return GenerationResult(answer=answer, sources=ctx, metadata={"mode": "chain_of_thought"})
