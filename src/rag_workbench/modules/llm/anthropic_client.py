from rag_workbench.core.interfaces import LLMClient
from rag_workbench.core.registry import register


@register("llm", "anthropic")
class AnthropicClient(LLMClient):
    def __init__(
        self, model: str = "claude-3-5-haiku-20241022", api_key: str = "", max_tokens: int = 1024
    ):
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens

    def complete(self, prompt, system=""):
        import anthropic

        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system
        return anthropic.Anthropic(api_key=self.api_key).messages.create(**kwargs).content[0].text
