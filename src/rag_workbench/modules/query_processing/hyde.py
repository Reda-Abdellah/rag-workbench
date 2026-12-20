from rag_workbench.core.interfaces import LLMClient, QueryProcessor
from rag_workbench.core.registry import register


@register("query_processor", "hyde")
class HyDEProcessor(QueryProcessor):
    SYSTEM = "Write a short factual document that directly answers the question. No preamble."

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def process(self, query):
        hyp = self.llm.complete(f"Write a short document that answers: {query}", system=self.SYSTEM)
        return [query, hyp.strip()]
