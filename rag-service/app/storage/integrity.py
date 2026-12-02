"""Independent integrity checks for snapshots.

This is deliberately a separate implementation of the rules the snapshot
engine follows (app.services.snapshot_engine.create_snapshot), not a call into
it: if the engine and this module ever disagree, the tests fail rather than
both being wrong the same way.

A snapshot's `state_hash` is sha256 of its canonical body -- seq, from_turn,
to_turn, prev_hash and facets -- and prev_hash is the previous snapshot's
state_hash, so each snapshot pins the whole chain before it. `meta`,
`created_at` and `exemplars_used` are not covered by the hash.
"""

import hashlib
import json
import re


BODY_FIELDS = ("seq", "from_turn", "to_turn", "prev_hash", "facets")

SNAPSHOT_NAME = re.compile(r"snapshot_(\d{3,})_([0-9a-f]{12})\.json")


def snapshot_name(snapshot: dict) -> str:

    return f"snapshot_{snapshot['seq']:03d}_{snapshot['state_hash'][:12]}.json"


def canonical_hash(snapshot: dict) -> str:

    body = {field: snapshot[field] for field in BODY_FIELDS}

    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify_snapshot(snapshot, name: str | None = None) -> list[str]:
    """Problems with one snapshot on its own (empty = fine). Messages carry no
    snapshot content."""

    if not isinstance(snapshot, dict):
        return ["snapshot is not an object"]

    missing = [f for f in (*BODY_FIELDS, "state_hash") if f not in snapshot]

    if missing:
        return [f"missing field(s): {', '.join(missing)}"]

    problems = []

    if canonical_hash(snapshot) != snapshot["state_hash"]:
        problems.append("state_hash does not match the content")

    if not isinstance(snapshot["seq"], int) or snapshot["seq"] < 1:
        problems.append("seq is not a positive integer")

    elif name is not None and snapshot_name(snapshot) != name:
        problems.append("file name does not match seq and state_hash")

    if isinstance(snapshot["from_turn"], int) and isinstance(snapshot["to_turn"], int) \
            and snapshot["from_turn"] > snapshot["to_turn"]:
        problems.append("from_turn is after to_turn")

    return problems


def verify_chain(items: list[tuple[str | None, dict]]) -> list[str]:
    """Problems in an ordered list of (file name, snapshot): every snapshot
    valid, seq 1..n with none missing, the first without a parent and each of
    the others pointing at the state_hash of the one before it."""

    problems = []
    previous = None

    for position, (name, snapshot) in enumerate(items, start=1):

        label = name or f"#{position}"

        problems += [f"{label}: {p}" for p in verify_snapshot(snapshot, name)]

        if not isinstance(snapshot, dict) or "seq" not in snapshot or "prev_hash" not in snapshot:
            previous = None
            continue

        if snapshot["seq"] != position:
            problems.append(f"{label}: expected seq {position}, found {snapshot['seq']} (a snapshot is missing or duplicated)")

        expected_parent = None if previous is None else previous.get("state_hash")

        if position == 1 and snapshot["prev_hash"] is not None:
            problems.append(f"{label}: the first snapshot has a parent that does not exist")

        elif position > 1 and snapshot["prev_hash"] != expected_parent:
            problems.append(f"{label}: parent hash does not match the previous snapshot")

        previous = snapshot

    return problems
