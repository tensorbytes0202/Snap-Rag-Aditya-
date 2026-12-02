import logging

from app.inference.embedders import build_embedder


_log = logging.getLogger(__name__)

_embedding_model = None


def get_embedding_model():

    global _embedding_model

    if _embedding_model is None:
        _log.info("Loading embedding model...")
        _embedding_model = build_embedder()

    return _embedding_model
