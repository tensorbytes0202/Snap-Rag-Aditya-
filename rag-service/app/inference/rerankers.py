from app.core.config import settings


class FastEmbedReranker:
    """FastEmbed cross-encoder with the CrossEncoder `predict` surface."""

    def __init__(self, model_name: str):

        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def predict(self, pairs):

        pairs = list(pairs)

        if not pairs:
            return []

        # One query per call in this code base; documents keep input order.
        scores = []
        for query in dict.fromkeys(q for q, _ in pairs):
            docs = [d for q, d in pairs if q == query]
            scores.append((query, list(self._model.rerank(query, docs))))

        if len(scores) == 1:
            return scores[0][1]

        by_query = dict(scores)
        cursor = {q: 0 for q in by_query}
        out = []
        for q, _ in pairs:
            out.append(by_query[q][cursor[q]])
            cursor[q] += 1
        return out


def build_reranker():

    provider = settings.RERANKER_PROVIDER

    if provider == "cross-encoder":
        from sentence_transformers import CrossEncoder
        # Chunks are ~800 characters, so 320 tokens cover query + chunk.
        return CrossEncoder(settings.CROSS_ENCODER_MODEL, max_length=320)

    if provider == "fastembed":
        return FastEmbedReranker(settings.FASTEMBED_RERANKER_MODEL)

    raise ValueError(f"unknown RERANKER_PROVIDER {provider!r}")
