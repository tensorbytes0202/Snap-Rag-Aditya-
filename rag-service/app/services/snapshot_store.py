"""Memory files of a chat, and the snapshot search index.

memory/<owner key>/<chat_id>/
    cqm.jsonl                      one line per measured turn (CIS + signals)
    state.jsonl                    versions of the conversation state
    snapshot_001_<hash12>.json     immutable snapshots, in order

The snapshot files are the source of truth. The Qdrant collection
SNAPSHOT_COLLECTION is a search index built from them, so a failed index
write never loses a snapshot.

Snapshots are written create-only (never overwritten) and are checked, on
write and on read, against the hash chain (see app.storage.integrity): a
snapshot that is corrupt, missing from the chain or inconsistent raises
StorageCorrupted rather than being skipped.
"""

import json
import logging
import uuid

from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    PayloadSchemaType,
    VectorParams,
)

from app.api.dependencies.qdrant import qdrant_client
from app.core.config import settings
from app.services.session_store import is_chat_id, user_key
from app.storage import PreconditionFailed, StorageCorrupted, get_chat_store, jsonl
from app.storage import integrity


_log = logging.getLogger(__name__)


def _prefix(user_id: str, chat_id: str) -> str:

    if not is_chat_id(chat_id):
        raise ValueError("malformed chat id")

    return f"memory/{user_key(user_id)}/{chat_id}/"


# ==========================================================
# Snapshots
# ==========================================================

def _encode(snapshot: dict) -> bytes:

    return json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8")


def _load_snapshots(user_id: str, chat_id: str) -> list[tuple[str, dict]]:

    store = get_chat_store()
    prefix = _prefix(user_id, chat_id)

    items = []

    for info in store.list(prefix):

        name = info.key[len(prefix):]

        if integrity.SNAPSHOT_NAME.fullmatch(name) is None:
            continue

        found = store.get(info.key)

        if found is None:
            raise StorageCorrupted(f"snapshot {name} disappeared while reading")

        try:
            items.append((name, json.loads(found.data.decode("utf-8"))))
        except (ValueError, UnicodeDecodeError) as exc:
            raise StorageCorrupted(f"snapshot {name} is not valid JSON") from exc

    return sorted(items, key=lambda item: item[0])


def _check(items: list[tuple[str, dict]], what: str) -> None:

    problems = integrity.verify_chain(items)

    if problems:
        _log.error("Snapshot integrity check failed for %s: %s", what, problems[:5])
        raise StorageCorrupted("snapshot integrity check failed: " + "; ".join(problems[:3]))


def list_snapshots(user_id: str, chat_id: str) -> list[dict]:
    """The chat's snapshots, oldest first. Raises StorageCorrupted if any is
    unreadable or the hash chain is broken (SNAPSHOT_VERIFY_ON_READ)."""

    items = _load_snapshots(user_id, chat_id)

    if settings.SNAPSHOT_VERIFY_ON_READ:
        _check(items, "a chat")

    return [snapshot for _, snapshot in items]


def save_snapshot(user_id: str, chat_id: str, snapshot: dict) -> None:
    """Write a snapshot once; an existing object is never overwritten.

    Saving the same snapshot again changes nothing (so a retry after a lost
    reply is safe); saving a different one under the same name raises. A new
    snapshot is verified first -- its own hash, and that it extends the chat's
    existing chain -- so a wrong snapshot is refused, not stored."""

    store = get_chat_store()

    name = integrity.snapshot_name(snapshot)
    key = _prefix(user_id, chat_id) + name
    data = _encode(snapshot)

    def already_there() -> bool:
        """True if this very snapshot is stored; raises if another is."""

        existing = store.get(key)

        if existing is None:
            return False

        if existing.data != data:
            raise StorageCorrupted(f"a different snapshot already exists as {name}")

        return True

    if already_there():
        return

    _check([*_load_snapshots(user_id, chat_id), (name, snapshot)], "a new snapshot")

    try:
        store.put(key, data, if_none_match=True)
    except PreconditionFailed:
        already_there()                      # the same bytes won a race (or raises)


def index_snapshot(user_id: str, chat_id: str, snapshot: dict, text: str, vector: list[float]) -> None:
    """Add a snapshot to the search index (one point per snapshot)."""

    collection = settings.SNAPSHOT_COLLECTION

    if collection not in [c.name for c in qdrant_client.get_collections().collections]:
        qdrant_client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=settings.EMBEDDING_DIM, distance=Distance.COSINE),
        )

    # Qdrant Cloud requires an index on every field a filter uses.
    for field in ("user_key", "chat_id"):
        qdrant_client.create_payload_index(
            collection_name=collection,
            field_name=field,
            field_schema=PayloadSchemaType.KEYWORD,
        )

    qdrant_client.upsert(
        collection_name=collection,
        points=[PointStruct(
            id=str(uuid.UUID(snapshot["state_hash"][:32])),
            vector=vector,
            payload={
                "user_key": user_key(user_id),
                "chat_id": chat_id,
                "seq": snapshot["seq"],
                "state_hash": snapshot["state_hash"],
                "from_turn": snapshot["from_turn"],
                "to_turn": snapshot["to_turn"],
                "text": text,
            },
        )],
    )


# ==========================================================
# CQM log
# ==========================================================

def read_cqm(user_id: str, chat_id: str) -> list[dict]:

    return jsonl.read_records(get_chat_store(), _prefix(user_id, chat_id) + "cqm.jsonl")


def append_cqm(user_id: str, chat_id: str, record: dict) -> None:

    jsonl.append_record(get_chat_store(), _prefix(user_id, chat_id) + "cqm.jsonl", lambda records: dict(record), uuid.uuid4().hex)


# ==========================================================
# Conversation state versions
# ==========================================================

def read_state_versions(user_id: str, chat_id: str) -> list[dict]:
    """Every saved version of the conversation state, oldest first."""

    return jsonl.read_records(get_chat_store(), _prefix(user_id, chat_id) + "state.jsonl")


def append_state_version(user_id: str, chat_id: str, record: dict) -> None:
    """Versions are appended, never rewritten: the state has a history."""

    jsonl.append_record(get_chat_store(), _prefix(user_id, chat_id) + "state.jsonl", lambda records: dict(record), uuid.uuid4().hex)


# ==========================================================
# Deleting a chat's memory
# ==========================================================

def delete_chat_memory(user_id: str, chat_id: str) -> None:
    """Remove the chat's memory (snapshots, CQM log, state versions) and its
    snapshot points from the search index. Idempotent."""

    get_chat_store().delete_prefix(_prefix(user_id, chat_id))

    try:
        qdrant_client.delete(
            collection_name=settings.SNAPSHOT_COLLECTION,
            points_selector=FilterSelector(filter=Filter(must=[
                FieldCondition(key="user_key", match=MatchValue(value=user_key(user_id))),
                FieldCondition(key="chat_id", match=MatchValue(value=chat_id)),
            ])),
        )
    except Exception:
        # The index collection only exists once a snapshot has been taken.
        _log.debug("No snapshot index entries removed for chat %s", chat_id, exc_info=True)
