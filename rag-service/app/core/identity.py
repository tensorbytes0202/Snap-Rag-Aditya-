"""Who owns data: the one place that turns a user id into an owner key.

Everything a user owns (vectors, BM25 indexes, PDFs, chats, memory) is
scoped by this key, so two users can hold documents with the same name
without ever seeing each other's.
"""

import hashlib
import re


_OWNER_KEY = re.compile(r"[0-9a-f]{16}")


def owner_key(user_id: str) -> str:
    """Stable, filesystem- and object-key-safe key of a user. The user id
    comes from the verified JWT; it is hashed so it can never inject a path."""

    if not isinstance(user_id, str) or not user_id:
        raise ValueError("a user id is required")

    return hashlib.sha256(user_id.encode()).hexdigest()[:16]


def require_owner_key(value) -> str:
    """Return `value` if it is a well-formed owner key, else raise. Used at
    every storage / vector boundary so a missing or malformed owner can never
    turn into an unscoped (cross-user) operation."""

    if not isinstance(value, str) or _OWNER_KEY.fullmatch(value) is None:
        raise ValueError("a valid owner key is required")

    return value
