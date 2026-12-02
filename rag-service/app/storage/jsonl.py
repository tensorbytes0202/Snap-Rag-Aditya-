"""Append-only JSONL logs on an object store, safe against retries.

An object store cannot append, so an append reads the object and writes it
back with a compare-and-swap (`if_match`). That alone is not enough: if the
write succeeds but the reply is lost (a timeout), a naive retry would append
the record a second time. So every record carries an event id, `eid`:

  * before each attempt the log is re-read and, if the `eid` is already in
    it, the earlier attempt did commit and nothing is written again;
  * a lost reply makes the next compare-and-swap fail (the etag moved on),
    which leads to the same re-read.

The record format is the existing one plus the one extra key, `eid`. Lines
already in the log are never rewritten: new bytes are only added at the end.
"""

import json
import logging
import random
import time

from app.core import metrics
from app.storage.base import ObjectStore, PreconditionFailed, StorageCorrupted, StorageUnavailable


_log = logging.getLogger(__name__)

# Backend failures (a retry may or may not find the write already applied) and
# lost compare-and-swap races are budgeted separately: a busy log may lose
# many races without anything being wrong.
MAX_FAILURES = 6
MAX_RACES = 60


def parse_log(data: bytes) -> tuple[list[dict], list[dict]]:
    """(records, problems). Records come in order with duplicates (same `eid`)
    dropped. A line that cannot be read is never silently lost: it is returned
    as a problem, {"line": n, "kind": ...}, where kind is "truncated_tail" (the
    last line, cut off by a crash mid-write: expected and harmless) or
    "corrupt" (anywhere else: something is wrong)."""

    lines = data.decode("utf-8", errors="replace").split("\n")
    last = max((i for i, line in enumerate(lines) if line.strip()), default=-1)

    records, problems, seen = [], [], set()

    for index, line in enumerate(lines):

        if not line.strip():
            continue

        try:
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("not an object")
        except ValueError:
            torn = index == last and not data.endswith(b"\n")
            problems.append({"line": index + 1, "kind": "truncated_tail" if torn else "corrupt"})
            continue

        eid = record.get("eid")

        if eid is not None:
            if eid in seen:
                continue
            seen.add(eid)

        records.append(record)

    return records, problems


def parse_records(data: bytes) -> list[dict]:
    """parse_log without the problem list (for callers that only append)."""

    return parse_log(data)[0]


def read_records(store: ObjectStore, key: str, *, strict: bool = False) -> list[dict]:
    """The log's records. [] only when the log does not exist: a backend
    failure raises StorageUnavailable instead of looking like an empty log.

    Unreadable lines are reported (a warning with their line numbers, never
    their content, and a metric). With `strict`, a corrupt line -- not just a
    truncated tail -- raises StorageCorrupted."""

    found = store.get(key)

    if found is None:
        return []

    records, problems = parse_log(found.data)

    if problems:

        corrupt = [p["line"] for p in problems if p["kind"] == "corrupt"]

        _log.warning(
            "Log %s has %d unreadable line(s): corrupt %s, truncated tail %s",
            key, len(problems), corrupt[:10], any(p["kind"] == "truncated_tail" for p in problems),
        )

        metrics.inc("snaprag_storage_unreadable_lines_total", len(problems))

        if strict and corrupt:
            raise StorageCorrupted(f"{key}: corrupt line(s) {corrupt[:10]}")

    return records


def inspect_log(store: ObjectStore, key: str) -> dict:
    """A read-only health report of one log, for the integrity tools."""

    found = store.get(key)

    if found is None:
        return {"key": key, "exists": False, "records": 0, "problems": []}

    records, problems = parse_log(found.data)

    return {"key": key, "exists": True, "records": len(records), "problems": problems,
            "without_eid": sum(1 for r in records if "eid" not in r)}


def append_record(
    store: ObjectStore,
    key: str,
    make_record,
    eid: str,
    *,
    max_failures: int = MAX_FAILURES,
    max_races: int = MAX_RACES,
    sleep=time.sleep,
) -> dict:
    """Append one record exactly once and return it.

    `make_record(existing_records)` builds the record from the log as it is
    at the moment of the attempt (so e.g. the turn number is never stale);
    `eid` identifies the event across retries.
    """

    failures = races = 0

    while True:

        if failures + races:
            delay = min(0.02 * 2 ** min(failures + races, 6), 1.0)
            sleep(delay * (0.5 + random.random()))

        try:
            found = store.get(key)
        except StorageUnavailable:
            failures += 1
            if failures >= max_failures:
                raise
            continue

        existing = b"" if found is None else found.data

        records = parse_records(existing)

        for record in records:
            if record.get("eid") == eid:
                return record

        record = {**make_record(records), "eid": eid}

        # Start on a fresh line even if a crash left a partial one behind.
        prefix = b"" if not existing or existing.endswith(b"\n") else b"\n"

        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")

        try:
            if found is None:
                store.put(key, line, if_none_match=True)
            else:
                store.put(key, existing + prefix + line, if_match=found.etag)
            return record

        except PreconditionFailed:
            races += 1
            if races >= max_races:
                raise StorageUnavailable("the log is too contended to append") from None

        except StorageUnavailable:
            # Ambiguous: it may have been written. The next attempt re-reads
            # and finds the eid if so.
            failures += 1
            if failures >= max_failures:
                raise StorageUnavailable("the append could not be confirmed") from None
