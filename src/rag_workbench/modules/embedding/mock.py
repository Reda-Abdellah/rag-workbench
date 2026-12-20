from rag_workbench.core.interfaces import Embedder
from rag_workbench.core.registry import register


@register("embedder", "mock")
class MockEmbedder(Embedder):
    def __init__(self, dim: int = 16):
        self.dim = dim

    def embed(self, texts):
        result = []
        for t in texts:
            seed = sum(ord(c) for c in t[:50])
            vec = [(seed * (i + 1) % 256) / 255.0 for i in range(self.dim)]
            n = sum(x**2 for x in vec) ** 0.5 or 1.0
            result.append([x / n for x in vec])
        return result
