import json
import urllib.request

from rag_workbench.core.interfaces import LLMClient
from rag_workbench.core.registry import register


@register("llm", "ollama")
class OllamaClient(LLMClient):
    def __init__(self, model: str = "llama3", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, prompt, system=""):
        payload = json.dumps(
            {"model": self.model, "prompt": prompt, "system": system, "stream": False}
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["response"]
