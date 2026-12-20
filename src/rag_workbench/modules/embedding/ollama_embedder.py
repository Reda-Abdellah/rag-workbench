"""
Ollama embedder — calls POST /api/embed on a local Ollama server.
No extra Python package required beyond stdlib (uses urllib).
"""

import json
import urllib.error
import urllib.request

from rag_workbench.core.interfaces import Embedder
from rag_workbench.core.registry import register

# Known dims so we don't need a test call when dim is requested
KNOWN_DIMS = {
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "all-minilm": 384,
    "all-minilm:l6-v2": 384,
    "snowflake-arctic-embed": 1024,
    "bge-m3": 1024,
}


@register("embedder", "ollama")
class OllamaEmbedder(Embedder):
    """Embed text using an Ollama embedding model (nomic-embed-text, mxbai-embed-large, …)."""

    def __init__(
        self, model_name: str = "nomic-embed-text", base_url: str = "http://localhost:11434"
    ):
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self._dim: int | None = None

    # ── Public interface ──────────────────────────────────────────────────────
    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = json.dumps({"model": self.model_name, "input": texts}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}. Is `ollama serve` running?  Error: {e}"
            ) from e
        embeddings = data.get("embeddings") or data.get("embedding")
        if not embeddings:
            raise ValueError(f"Unexpected Ollama response: {data}")
        if isinstance(embeddings[0], float):  # single embedding returned as flat list
            embeddings = [embeddings]
        return embeddings

    @property
    def dim(self) -> int:
        if self._dim is not None:
            return self._dim
        # Check known dims first (avoids a network call)
        base = self.model_name.split(":")[0]
        if base in KNOWN_DIMS:
            self._dim = KNOWN_DIMS[base]
            return self._dim
        # Fall back to a single test embed
        result = self.embed(["dim_probe"])
        self._dim = len(result[0])
        return self._dim

    def ping(self) -> bool:
        """Return True if Ollama is reachable and the model is available."""
        try:
            self.embed(["ping"])
            return True
        except Exception:
            return False
