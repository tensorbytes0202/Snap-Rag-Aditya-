from qdrant_client import QdrantClient

from app.core.config import settings


def _build_client() -> QdrantClient:
    # Hosted Qdrant (Cloud) is addressed by URL + API key; local by host/port.
    if settings.QDRANT_URL:
        return QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY or None,
        )

    return QdrantClient(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
    )


qdrant_client = _build_client()
