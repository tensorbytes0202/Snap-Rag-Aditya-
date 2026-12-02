import logging

from app.core.config import settings


_log = logging.getLogger(__name__)


class FastEmbedEmbedder:
    """FastEmbed (ONNX) with the SentenceTransformer `encode` surface."""

    def __init__(self, model_name: str):

        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name)

    def encode(self, texts, normalize_embeddings: bool = True):

        import numpy as np

        single = isinstance(texts, str)
        vectors = np.array(list(self._model.embed([texts] if single else list(texts))), dtype="float32")

        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)

        return vectors[0] if single else vectors


def build_embedder():

    provider = settings.EMBEDDING_PROVIDER

    if provider == "sentence-transformers":
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(settings.EMBEDDING_MODEL)

    if provider == "fastembed":
        return FastEmbedEmbedder(settings.EMBEDDING_MODEL)

    raise ValueError(f"unknown EMBEDDING_PROVIDER {provider!r}")
