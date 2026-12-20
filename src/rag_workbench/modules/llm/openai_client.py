from rag_workbench.core.interfaces import LLMClient
from rag_workbench.core.registry import register


@register("llm", "openai")
class OpenAIClient(LLMClient):
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt, system=""):
        from openai import OpenAI

        msgs = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        return (
            OpenAI(api_key=self.api_key)
            .chat.completions.create(
                model=self.model,
                messages=msgs,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            .choices[0]
            .message.content
        )
