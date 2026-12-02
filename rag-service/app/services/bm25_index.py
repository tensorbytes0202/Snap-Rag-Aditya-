import logging
import pickle

from app.services.document_paths import bm25_index_key, bm25_staged_key
from app.storage import StorageCorrupted, get_store

# NOTE: pickle is used here for the BM25 index cache. These objects are
# generated and read back by this service only (never accepted from a
# client), so this is not a deserialization-of-untrusted-data concern.
# They are kept in the object store under the owner's own prefix.

_log = logging.getLogger(__name__)


def stage_index(owner_key, document_name, bm25, chunks) -> str:
    """
    Serialize `bm25`/`chunks` to a staged object and return its key, WITHOUT
    touching the owner's current index for document_name.

    Callers finish the swap with commit_index (atomic replace of the final
    object) once every other fallible step of a re-index has also succeeded,
    or discard_staged_index to clean up on failure -- this is what lets a
    re-upload leave the old BM25 index untouched when a later step (e.g. the
    Qdrant vector swap) fails.
    """

    key = bm25_staged_key(owner_key, document_name)

    get_store().put(key, pickle.dumps({"bm25": bm25, "chunks": chunks}), if_none_match=True)

    return key


def commit_index(staged_key: str, owner_key: str, document_name: str) -> None:
    """Atomically publish a staged index as the current one for the owner's
    `document_name` (never a window with no index, or a partial one)."""

    store = get_store()

    store.copy(staged_key, bm25_index_key(owner_key, document_name))
    store.delete(staged_key)


def discard_staged_index(staged_key: str) -> None:
    """Remove a staged index that will never be committed."""

    if staged_key:
        get_store().delete(staged_key)


def load_index(owner_key, document_name):
    """The owner's index, or None if the document has none. An index that
    exists but cannot be read raises StorageCorrupted."""

    found = get_store().get(bm25_index_key(owner_key, document_name))

    if found is None:
        return None

    try:
        return pickle.loads(found.data)
    except Exception as exc:
        _log.error("BM25 index of a document is unreadable")
        raise StorageCorrupted("a BM25 index is unreadable") from exc
