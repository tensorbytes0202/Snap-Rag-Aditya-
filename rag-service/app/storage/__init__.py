"""Object storage: one interface, a local-folder backend for development.

    from app.storage import get_store
    store = get_store()

Every persistent file of the service goes through it (see docs/STORAGE.md).
"""

from app.core.config import settings
from app.storage.base import (
    InvalidKey,
    ObjectInfo,
    ObjectStore,
    PreconditionFailed,
    StorageCorrupted,
    StorageDenied,
    StorageError,
    StorageUnavailable,
    StoredObject,
)
from app.storage.local import LocalStore


def _backend(root: str) -> ObjectStore:

    if settings.STORAGE_BACKEND == "local":
        return LocalStore(root)

    if settings.STORAGE_BACKEND == "r2":
        raise NotImplementedError("The R2 backend is not implemented yet.")

    raise ValueError(f"Unknown STORAGE_BACKEND {settings.STORAGE_BACKEND!r}; use 'local' or 'r2'.")


def get_store() -> ObjectStore:
    """The store for documents (PDFs, BM25 indexes), the document registry,
    active documents and usage counters.

    The local backend is rooted at STORAGE_DIR itself, so files written by
    earlier versions (chats/, memory/, ...) are read in place."""

    return _backend(settings.STORAGE_DIR)


def get_chat_store() -> ObjectStore:
    """The store for conversation logs and memory (chats/, memory/).

    Normally the same as get_store(); benchmarks set MEMORY_ROOT to keep their
    throw-away chats apart from the real documents."""

    return _backend(settings.MEMORY_ROOT or settings.STORAGE_DIR)


__all__ = [
    "InvalidKey",
    "LocalStore",
    "ObjectInfo",
    "ObjectStore",
    "PreconditionFailed",
    "StorageCorrupted",
    "StorageDenied",
    "StorageError",
    "StorageUnavailable",
    "StoredObject",
    "get_chat_store",
    "get_store",
]
