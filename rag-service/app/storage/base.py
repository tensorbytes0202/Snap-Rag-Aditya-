"""The object-store interface the persistence code is written against.

Two backends implement it: LocalStore (a folder, for development) and, in a
later phase, an S3-compatible one for Cloudflare R2. The operations are the
subset both can honour exactly:

    put(..., if_none_match=True)   create-only: never overwrites (snapshots)
    put(..., if_match=etag)        compare-and-swap (appending to a log)

An etag is an opaque string that changes whenever the content changes.
"""

import re
from dataclasses import dataclass
from typing import Protocol


class StorageError(Exception):
    """Base class of storage failures."""


class StorageUnavailable(StorageError):
    """The backend could not be reached or failed. Never the same thing as
    "missing": callers must not treat it as an empty result."""


class StorageDenied(StorageError):
    """The backend refused access (permissions, a locked file). Not transient:
    retrying will not help."""


class StorageCorrupted(StorageError):
    """Stored data exists but cannot be trusted or parsed (bad JSON, a broken
    snapshot chain). Never the same as "missing" or "empty"."""


class PreconditionFailed(StorageError):
    """A conditional write lost: the object exists (create-only) or changed
    since it was read (compare-and-swap)."""


class InvalidKey(StorageError, ValueError):
    """The key is not a well-formed, safe object key."""


@dataclass(frozen=True)
class StoredObject:
    data: bytes
    etag: str


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    etag: str
    modified: float = 0.0        # seconds since the epoch


# A key is "/"-separated segments of letters, digits and . _ = - ; no empty,
# "." or ".." segment, so it can never leave its prefix or be ambiguous.
_SEGMENT = re.compile(r"[A-Za-z0-9._=\-]{1,200}")
MAX_KEY_LENGTH = 512

# Backends stage writes under names with this prefix; keys may not use it.
TEMP_PREFIX = ".tmp-"


def validate_key(key: str) -> str:

    if not isinstance(key, str) or not key or len(key) > MAX_KEY_LENGTH:
        raise InvalidKey("invalid object key")

    for segment in key.split("/"):
        if (
            segment in ("", ".", "..")
            or segment.startswith(TEMP_PREFIX)
            or _SEGMENT.fullmatch(segment) is None
        ):
            raise InvalidKey("invalid object key")

    return key


def validate_prefix(prefix: str) -> str:
    """A prefix is a key that ends in "/" (a whole "folder"), so
    delete_prefix("a/b/") can never also match "a/bc"."""

    if not isinstance(prefix, str) or not prefix.endswith("/"):
        raise InvalidKey("a prefix must end with '/'")

    validate_key(prefix[:-1])

    return prefix


class ObjectStore(Protocol):

    def get(self, key: str) -> StoredObject | None:
        """The object, or None if it does not exist."""

    def head(self, key: str) -> ObjectInfo | None:
        """Size and etag without the body, or None."""

    def put(
        self,
        key: str,
        data: bytes,
        *,
        if_none_match: bool = False,
        if_match: str | None = None,
    ) -> str:
        """Write atomically (readers see the old or the new object, never a
        partial one) and return the new etag. Raises PreconditionFailed when
        `if_none_match` and the key exists, or when `if_match` is not the
        current etag (or the key is missing)."""

    def delete(self, key: str) -> bool:
        """True if something was deleted. Idempotent."""

    def delete_prefix(self, prefix: str) -> int:
        """Delete every object under `prefix` (ends with "/"); returns the
        count. Idempotent."""

    def list(self, prefix: str) -> list[ObjectInfo]:
        """Objects under `prefix`, sorted by key."""

    def copy(self, source: str, destination: str, *, if_none_match: bool = False) -> str:
        """Copy within the store; returns the new etag. Raises
        PreconditionFailed for create-only copies onto an existing key."""
