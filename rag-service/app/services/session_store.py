"""Chat sessions: one append-only JSONL log per chat, on the object store.

chats/<owner key>/<chat_id>.jsonl holds one line per turn (a question and its
answer). Lines are only ever appended, never rewritten, so the log is the full,
unmodified record of the conversation: later phases compress old turns into
snapshots and verify reconstructions against this record.

Every append carries an event id (`eid`), so a retry after a lost reply cannot
add a turn twice (see app.storage.jsonl). Logs written before event ids existed
are read as they are.

A failing store raises; it is never reported as an empty or missing chat.
"""

import re
import time
import uuid

from app.core.identity import owner_key
from app.storage import get_chat_store
from app.storage import jsonl


_CHAT_ID = re.compile(r"[0-9a-f]{32}")


def user_key(user_id: str) -> str:
    """Folder name for a user. The id comes from the JWT; hashed so it is
    always a safe folder name."""

    return owner_key(user_id)


def is_chat_id(chat_id) -> bool:

    return isinstance(chat_id, str) and _CHAT_ID.fullmatch(chat_id) is not None


def user_prefix(user_id: str) -> str:

    return f"chats/{user_key(user_id)}/"


def chat_key(user_id: str, chat_id: str) -> str | None:
    """None for a malformed chat id, so a request can never reach a key
    outside the user's own prefix."""

    if not is_chat_id(chat_id):
        return None

    return f"{user_prefix(user_id)}{chat_id}.jsonl"


# ==========================================================
# Chats
# ==========================================================

def create_chat(user_id: str) -> str:

    chat_id = uuid.uuid4().hex

    get_chat_store().put(chat_key(user_id, chat_id), b"", if_none_match=True)

    return chat_id


def chat_exists(user_id: str, chat_id: str) -> bool:

    key = chat_key(user_id, chat_id)

    return key is not None and get_chat_store().head(key) is not None


def get_turns(user_id: str, chat_id: str) -> list[dict]:

    key = chat_key(user_id, chat_id)

    return [] if key is None else jsonl.read_records(get_chat_store(), key)


def append_turn(user_id: str, chat_id: str, question: str, answer: str, **extra) -> dict:
    """Record one question/answer turn; `extra` holds metadata such as the
    document, citations and verification result."""

    key = chat_key(user_id, chat_id)

    if key is None:
        raise ValueError("malformed chat id")

    def make(records):
        return {
            "turn": len(records) + 1,
            "ts": round(time.time(), 3),
            "question": question,
            "answer": answer,
            **extra,
        }

    return jsonl.append_record(get_chat_store(), key, make, uuid.uuid4().hex)


def list_chats(user_id: str) -> list[dict]:
    """The user's chats, most recently updated first."""

    store = get_chat_store()
    prefix = user_prefix(user_id)

    chats = []

    for info in store.list(prefix):

        name = info.key[len(prefix):]
        chat_id = name.removesuffix(".jsonl")

        if "/" in name or not name.endswith(".jsonl") or not is_chat_id(chat_id):
            continue

        turns = jsonl.read_records(store, info.key)

        chats.append({
            "chat_id": chat_id,
            "title": turns[0]["question"][:80] if turns else "New chat",
            "turns": len(turns),
            "updated_at": info.modified,
        })

    return sorted(chats, key=lambda chat: chat["updated_at"], reverse=True)


def delete_chat(user_id: str, chat_id: str) -> bool:
    """Delete a chat's turn log. The caller removes its memory files too
    (snapshot_store.delete_chat_memory). False if the chat does not exist."""

    key = chat_key(user_id, chat_id)

    return key is not None and get_chat_store().delete(key)
