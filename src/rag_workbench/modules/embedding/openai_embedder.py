from rag_workbench.core.interfaces import Embedder
from rag_workbench.core.registry import register


@register("embedder", "openai")
class OpenAIEmbedder(Embedder):
    def __init__(self, model: str = "text-embedding-3-small", api_key: str = ""):
        self.model = model
        self.api_key = api_key

    def embed(self, texts):
        from openai import OpenAI

        resp = OpenAI(api_key=self.api_key).embeddings.create(input=texts, model=self.model)
        return [e.embedding for e in resp.data]
