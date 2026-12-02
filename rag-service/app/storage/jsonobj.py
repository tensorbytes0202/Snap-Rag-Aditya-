"""Small JSON documents (registries, counters) on an object store.

Updates are read-modify-write with a compare-and-swap, so concurrent writers
(threads, or later several instances) never overwrite each other's change: the
loser re-reads and applies its change to the newer document.

A change must therefore be a function of the current document. For a change
that is not naturally idempotent (a counter increment), pass an `op_id`: it is
recorded in the document with the change's result, so an attempt that was
committed but whose reply was lost is recognised and not applied twice.
"""

import json
import logging
import random
import time

from app.storage.base import ObjectStore, PreconditionFailed, StorageCorrupted, StorageUnavailable


_log = logging.getLogger(__name__)

MAX_FAILURES = 6
MAX_RACES = 60

OPS_KEY = "_ops"
OPS_KEPT = 20


def _parse(key: str, data: bytes) -> dict:

    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise StorageCorrupted(f"{key} is not valid JSON") from exc

    if not isinstance(value, dict):
        raise StorageCorrupted(f"{key} is not a JSON object")

    return value


def read_json(store: ObjectStore, key: str, default_factory=dict) -> dict:
    """The document, `default_factory()` if it does not exist. Unreadable JSON
    or an unavailable backend raises; neither is treated as "empty"."""

    found = store.get(key)

    if found is None:
        return default_factory()

    data = _parse(key, found.data)
    data.pop(OPS_KEY, None)

    return data


def update_json(
    store: ObjectStore,
    key: str,
    mutate,
    default_factory=dict,
    *,
    op_id: str | None = None,
    max_failures: int = MAX_FAILURES,
    max_races: int = MAX_RACES,
    sleep=time.sleep,
):
    """Apply `mutate(document)` (which edits the dict in place and returns a
    result) and store the outcome; returns the result. If `mutate` raises,
    nothing is written."""

    failures = races = 0

    while True:

        if failures + races:
            sleep(min(0.02 * 2 ** min(failures + races, 6), 1.0) * (0.5 + random.random()))

        try:
            found = store.get(key)
        except StorageUnavailable:
            failures += 1
            if failures >= max_failures:
                raise
            continue

        data = default_factory() if found is None else _parse(key, found.data)

        if op_id is not None and op_id in data.get(OPS_KEY, {}):
            return data[OPS_KEY][op_id]

        result = mutate(data)

        if op_id is not None:
            ops = data.setdefault(OPS_KEY, {})
            ops[op_id] = result
            while len(ops) > OPS_KEPT:
                ops.pop(next(iter(ops)))

        body = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")

        if found is not None and body == found.data:
            return result

        try:
            if found is None:
                store.put(key, body, if_none_match=True)
            else:
                store.put(key, body, if_match=found.etag)
            return result

        except PreconditionFailed:
            races += 1
            if races >= max_races:
                raise StorageUnavailable(f"{key} is too contended to update") from None

        except StorageUnavailable:
            failures += 1
            if failures >= max_failures:
                raise StorageUnavailable(f"the update of {key} could not be confirmed") from None
