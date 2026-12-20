from rag_workbench.core.interfaces import Embedder
from rag_workbench.core.registry import register


@register("embedder", "sentence-transformer")
class SentenceTransformerEmbedder(Embedder):
    """Local embeddings through sentence-transformers.

    Asymmetric models need different prompts for queries and passages: the E5 family
    expects ``query_prefix="query: "`` and ``passage_prefix="passage: "``. Leaving them
    empty silently costs retrieval quality (see bench/ for the measured gap).
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        query_prefix: str = "",
        passage_prefix: str = "",
        normalize: bool = True,
        batch_size: int = 32,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        self.normalize = normalize
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def _get(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        return (
            self._get()
            .encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            .tolist()
        )

    def embed(self, texts):
        return self._encode([self.passage_prefix + t for t in texts])

    def embed_query(self, text):
        return self._encode([self.query_prefix + text])[0]
