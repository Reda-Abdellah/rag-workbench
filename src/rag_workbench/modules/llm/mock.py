from rag_workbench.core.interfaces import LLMClient
from rag_workbench.core.registry import register


@register("llm", "mock")
class MockLLMClient(LLMClient):
    def __init__(self, response: str = "Mock answer based on context."):
        self.response = response
        self.call_count = 0

    def complete(self, prompt: str, system: str = "") -> str:
        self.call_count += 1
        return self.response
