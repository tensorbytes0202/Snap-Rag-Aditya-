from typing import Protocol, Sequence


class Embedder(Protocol):
    """Same surface the code base already uses from SentenceTransformer."""

    def encode(self, texts, normalize_embeddings: bool = True): ...


class Reranker(Protocol):
    """Same surface as CrossEncoder.predict: one relevance score per pair."""

    def predict(self, pairs: Sequence[tuple[str, str]]): ...
