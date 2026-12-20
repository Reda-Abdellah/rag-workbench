from rag_workbench.core.interfaces import LLMClient, QueryProcessor
from rag_workbench.core.registry import register


@register("query_processor", "multi_query")
class MultiQueryProcessor(QueryProcessor):
    SYSTEM = (
        "You generate search query paraphrases. "
        "Return ONLY the queries, one per line, no numbering or explanation."
    )

    def __init__(self, llm: LLMClient, n: int = 3):
        self.llm = llm
        self.n = n

    def process(self, query: str) -> list:
        prompt = "Generate " + str(self.n) + " different phrasings of:\n" + query
        raw = self.llm.complete(prompt, system=self.SYSTEM)
        variants = [line.strip() for line in raw.strip().splitlines() if line.strip()]
        return [query] + variants[: self.n]
