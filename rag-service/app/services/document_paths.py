"""Object keys of a user's files for a document.

Both are scoped by the owner key first, so two users' "report.pdf" are two
different objects, and an owner key is required (a missing or malformed one
raises, it never falls back to a shared location):

    documents/<owner key>/<name hash>/source.pdf     the uploaded PDF
    documents/<owner key>/<name hash>/bm25.pkl       its keyword index

The filename itself is not part of the key: it can hold spaces, unicode and
characters an object key must not, so it is hashed. The registry maps a
user's filename to its entry; the name hash is how both locate the objects.
"""

import hashlib
import uuid

from app.core.identity import require_owner_key


def _safe_name(filename: str) -> str:

    if (
        not isinstance(filename, str)
        or not filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
    ):
        raise ValueError(f"Invalid filename: {filename!r}")

    return filename


def name_hash(filename: str) -> str:

    return hashlib.sha256(_safe_name(filename).encode("utf-8")).hexdigest()[:32]


def document_prefix(owner_key: str, filename: str) -> str:
    """Everything stored for one of a user's documents (ends with "/")."""

    return f"documents/{require_owner_key(owner_key)}/{name_hash(filename)}/"


def raw_pdf_key(owner_key: str, filename: str) -> str:

    return document_prefix(owner_key, filename) + "source.pdf"


def bm25_index_key(owner_key: str, filename: str) -> str:

    return document_prefix(owner_key, filename) + "bm25.pkl"


def bm25_staged_key(owner_key: str, filename: str) -> str:
    """A fresh key for an index that is written but not yet published."""

    return document_prefix(owner_key, filename) + f"bm25.staged-{uuid.uuid4().hex}.pkl"
