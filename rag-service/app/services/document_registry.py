import logging

from app.core.identity import owner_key
from app.storage import get_store
from app.storage.jsonobj import read_json, update_json


logger = logging.getLogger(__name__)

# A document is identified by (owner, filename): two users can each hold a
# "report.pdf". The registry maps "<owner key>/<filename>" to its entry; a
# filename never contains "/" (see pdf_service), so the key is unambiguous.
# Active documents map a user id to the filename of one of that user's own
# documents.
#
# Both live in the object store as small JSON objects and are changed with a
# compare-and-swap (see app.storage.jsonobj), so concurrent requests -- and,
# later, several instances -- cannot overwrite each other's change. Every
# change below is idempotent.
#
# document_registry.json (the older registry, keyed by filename alone) is
# never read or written here: its entries have no verified owner. See
# app.tools.legacy_preview.

REGISTRY_KEY = "document_registry_v2.json"
ACTIVE_KEY = "active_documents_v2.json"


def _load_registry() -> dict:

    return read_json(get_store(), REGISTRY_KEY)


def _load_active_documents() -> dict:

    return read_json(get_store(), ACTIVE_KEY)


def _key(user_id: str, document_name: str) -> str:

    return f"{owner_key(user_id)}/{document_name}"


def is_document_indexed(user_id, document_name):

    return _key(user_id, document_name) in _load_registry()


def register_document(
    user_id,
    document_name,
    pages,
    chunks,
):
    """Record `document_name` as one of `user_id`'s documents (replacing that
    user's earlier entry of the same name) and make it their active one."""

    store = get_store()

    update_json(store, REGISTRY_KEY, lambda registry: registry.__setitem__(
        _key(user_id, document_name),
        {"pages": pages, "chunks": chunks, "uploaded_by": user_id},
    ))

    update_json(store, ACTIVE_KEY, lambda active: active.__setitem__(user_id, document_name))

    logger.info("Document registered: %s", document_name)


def get_documents(user_id):
    """The documents `user_id` uploaded, and no one else's."""

    prefix = owner_key(user_id) + "/"

    registry = _load_registry()

    return [
        {"name": key[len(prefix):], "pages": info["pages"], "chunks": info["chunks"]}
        for key, info in registry.items()
        if key.startswith(prefix)
    ]


def find_conflicting_name(user_id, document_name) -> str | None:
    """
    Return the name of one of `user_id`'s documents that differs from
    `document_name` only in letter case, or None -- whether nothing matches
    or the only match is the exact same name (a plain re-upload, not a
    conflict). Other users' documents never count.
    """

    names = [doc["name"] for doc in get_documents(user_id)]

    if document_name in names:
        return None

    # .casefold(), not .lower(): "Straße".lower() == "straße" (the
    # eszett is untouched), so comparing against "STRASSE".lower() ==
    # "strasse" would miss the conflict. .casefold() folds both to
    # "strasse", and matches how the concurrent-upload processing
    # guard compares names (document_service._reserve_for_processing).
    folded = document_name.casefold()

    for existing_name in names:
        if existing_name.casefold() == folded:
            return existing_name

    return None


def set_active_document(user_id: str, document_name: str) -> None:

    update_json(get_store(), ACTIVE_KEY, lambda active: active.__setitem__(user_id, document_name))

    logger.debug("Active document for %s set to %s", user_id, document_name)


def get_active_document(user_id: str) -> str | None:
    """The user's active document, only while it is still one of theirs."""

    active_documents = _load_active_documents()
    registry = _load_registry()

    name = active_documents.get(user_id)

    return name if name is not None and _key(user_id, name) in registry else None


def remove_document(user_id: str, document_name: str) -> bool:
    """Drop `user_id`'s `document_name` from the registry, and from the
    user's active-document pointer if it is that one. False if they have no
    such document. Files and vectors are removed by the delete route."""

    store = get_store()
    key = _key(user_id, document_name)

    removed = update_json(store, REGISTRY_KEY, lambda registry: registry.pop(key, None) is not None)

    if not removed:
        return False

    def forget(active):
        if active.get(user_id) == document_name:
            del active[user_id]

    update_json(store, ACTIVE_KEY, forget)

    logger.info("Document removed from registry: %s", document_name)

    return True
