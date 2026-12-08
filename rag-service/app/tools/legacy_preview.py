"""Read-only preview of the storage written before documents were owner-scoped.

    python -m app.tools.legacy_preview [--storage DIR] [--json] [--check-vectors]

It lists what the old layout holds and what a migration would have to decide.
It writes nothing -- not to the storage folder, not to Qdrant -- and it never
decides anything: ownership is reported as recorded, not applied.

What it reports
  * the old registry (document_registry.json, keyed by filename alone): every
    document, who the old registry says uploaded it, whether the PDF and the
    BM25 index files still exist
  * records whose ownership is unknown: UNRESOLVED, never guessed
  * chats and memory: found per owner key, with log health and the result of
    the snapshot hash-chain check. These keep their layout, so the app already
    reads them in place; the owner key is a hash, so it is only matched to a
    user id when the old registry names that user
  * files in raw/ and bm25_indexes/ that no registry entry accounts for
  * with --check-vectors: how many Qdrant points of each document have no
    owner_key (these are invisible to the app until someone migrates them)

The app itself never reads the old registry or the old raw/ and bm25_indexes/
folders, so none of this data is reachable by any user.
"""

import argparse
import json
import os
import sys

from app.core.env import load_root_env

load_root_env()

# The app's settings insist on these two secrets; this tool never uses them.
os.environ.setdefault("JWT_SECRET_KEY", "legacy-preview-unused")
os.environ.setdefault("LLM_GATEWAY_TOKEN", "legacy-preview-unused")

from app.core.identity import owner_key  # noqa: E402
from app.storage import integrity  # noqa: E402
from app.storage.jsonl import parse_log  # noqa: E402


def _read(path: str) -> bytes | None:

    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _json(path: str):

    data = _read(path)

    if data is None:
        return None, None

    try:
        return json.loads(data.decode("utf-8")), None
    except (ValueError, UnicodeDecodeError):
        return None, "unreadable JSON"


def classify(principal) -> str:
    """What kind of principal an id looks like. A real user and a test user
    cannot be told apart from the id alone; that needs the user table."""

    if not principal:
        return "unknown"

    if principal.startswith("guest-"):
        return "guest"

    if principal == "dev-user":
        return "dev"

    return "user"


def _owners(registry: dict) -> dict:
    """owner key -> principal, for the principals the old registry names."""

    return {owner_key(entry["uploaded_by"]): entry["uploaded_by"]
            for entry in registry.values()
            if isinstance(entry, dict) and entry.get("uploaded_by")}


def _documents(root: str, registry: dict) -> list[dict]:

    rows = []

    for name, entry in sorted(registry.items()):

        entry = entry if isinstance(entry, dict) else {}
        principal = entry.get("uploaded_by")

        rows.append({
            "name": name,
            "pages": entry.get("pages"),
            "chunks": entry.get("chunks"),
            "recorded_owner": principal,
            "kind": classify(principal),
            "owner_key": owner_key(principal) if principal else None,
            "pdf_present": os.path.isfile(os.path.join(root, "raw", name)),
            "bm25_present": os.path.isfile(os.path.join(root, "bm25_indexes", name + ".pkl")),
            # An owner is only recorded, never applied: nothing here changes who
            # can see the document (nobody can until it is migrated).
            "status": "ownership_recorded_not_applied" if principal else "UNRESOLVED",
        })

    return rows


def _chat_logs(root: str, owners: dict) -> list[dict]:

    base = os.path.join(root, "chats")
    rows = []

    for key in sorted(os.listdir(base)) if os.path.isdir(base) else []:

        folder = os.path.join(base, key)
        logs = [n for n in os.listdir(folder) if n.endswith(".jsonl")] if os.path.isdir(folder) else []
        records = corrupt = torn = without_eid = 0

        for name in logs:
            parsed, problems = parse_log(_read(os.path.join(folder, name)) or b"")
            records += len(parsed)
            corrupt += sum(1 for p in problems if p["kind"] == "corrupt")
            torn += sum(1 for p in problems if p["kind"] == "truncated_tail")
            without_eid += sum(1 for r in parsed if "eid" not in r)

        principal = owners.get(key)

        rows.append({
            "owner_key": key, "principal": principal, "kind": classify(principal),
            "status": "owner_matched_from_registry" if principal else "UNRESOLVED",
            "chats": len(logs), "turns": records, "turns_without_event_id": without_eid,
            "corrupt_lines": corrupt, "truncated_tails": torn,
        })

    return rows


def _memory(root: str, owners: dict) -> list[dict]:

    base = os.path.join(root, "memory")
    rows = []

    for key in sorted(os.listdir(base)) if os.path.isdir(base) else []:

        owner_dir = os.path.join(base, key)
        chats = snapshots = 0
        problems = []

        for chat_id in sorted(os.listdir(owner_dir)) if os.path.isdir(owner_dir) else []:

            chat_dir = os.path.join(owner_dir, chat_id)
            chats += 1
            items = []

            for name in sorted(os.listdir(chat_dir)):

                if integrity.SNAPSHOT_NAME.fullmatch(name) is None:
                    continue

                value, error = _json(os.path.join(chat_dir, name))

                if error:
                    problems.append(f"{chat_id[:8]}/{name}: {error}")
                    continue

                items.append((name, value))

            snapshots += len(items)
            problems += [f"{chat_id[:8]}/{p}" for p in integrity.verify_chain(items)]

        principal = owners.get(key)

        rows.append({
            "owner_key": key, "principal": principal, "kind": classify(principal),
            "status": "owner_matched_from_registry" if principal else "UNRESOLVED",
            "chats": chats, "snapshots": snapshots, "chain_problems": problems,
        })

    return rows


def _unaccounted(root: str, registry: dict) -> dict:

    names = set(registry)

    def listing(folder, suffix):
        path = os.path.join(root, folder)
        found = [n for n in os.listdir(path) if os.path.isfile(os.path.join(path, n))] if os.path.isdir(path) else []
        return [n for n in sorted(found) if not n.startswith(".") and n[:len(n) - len(suffix)] not in names]

    return {"raw": listing("raw", ""), "bm25_indexes": listing("bm25_indexes", ".pkl")}


def check_vectors(client, collection: str, names: list[str]) -> dict:
    """{document: {"points": n, "without_owner_key": m}} -- read-only counts."""

    from qdrant_client.models import FieldCondition, Filter, IsEmptyCondition, MatchValue, PayloadField

    result = {}

    for name in names:

        named = FieldCondition(key="document_name", match=MatchValue(value=name))

        total = client.count(collection_name=collection, count_filter=Filter(must=[named]), exact=True).count
        orphan = client.count(
            collection_name=collection,
            count_filter=Filter(must=[named, IsEmptyCondition(is_empty=PayloadField(key="owner_key"))]),
            exact=True,
        ).count

        result[name] = {"points": total, "without_owner_key": orphan}

    return result


def build_report(root: str, vectors: dict | None = None) -> dict:

    registry, error = _json(os.path.join(root, "document_registry.json"))
    registry = registry if isinstance(registry, dict) else {}

    owners = _owners(registry)
    documents = _documents(root, registry)

    if vectors:
        for row in documents:
            row["vectors"] = vectors.get(row["name"])

    v2, _ = _json(os.path.join(root, "document_registry_v2.json"))

    report = {
        "storage": os.path.abspath(root),
        "legacy_registry": {"present": os.path.isfile(os.path.join(root, "document_registry.json")),
                            "error": error, "documents": documents},
        "v2_registry_entries": len(v2) if isinstance(v2, dict) else 0,
        "chats": _chat_logs(root, owners),
        "memory": _memory(root, owners),
        "unaccounted_files": _unaccounted(root, registry),
    }

    unresolved = (
        [f"document {d['name']}" for d in documents if d["status"] == "UNRESOLVED"]
        + [f"chats of owner key {c['owner_key']}" for c in report["chats"] if c["status"] == "UNRESOLVED"]
        + [f"memory of owner key {m['owner_key']}" for m in report["memory"] if m["status"] == "UNRESOLVED"]
        + [f"file raw/{n}" for n in report["unaccounted_files"]["raw"]]
        + [f"file bm25_indexes/{n}" for n in report["unaccounted_files"]["bm25_indexes"]]
    )

    report["unresolved"] = unresolved
    report["summary"] = {
        "documents": len(documents),
        "documents_by_kind": {k: sum(1 for d in documents if d["kind"] == k) for k in sorted({d["kind"] for d in documents})},
        "chat_logs": sum(c["chats"] for c in report["chats"]),
        "snapshots": sum(m["snapshots"] for m in report["memory"]),
        "snapshot_chain_problems": sum(len(m["chain_problems"]) for m in report["memory"]),
        "corrupt_log_lines": sum(c["corrupt_lines"] for c in report["chats"]),
        "unresolved": len(unresolved),
    }

    return report


def render(report: dict) -> str:

    s = report["summary"]
    lines = [
        f"Legacy storage preview (read-only): {report['storage']}",
        f"  documents in the old registry : {s['documents']}  {s['documents_by_kind']}",
        f"  chat logs / snapshots         : {s['chat_logs']} / {s['snapshots']}"
        f"  (chain problems: {s['snapshot_chain_problems']}, corrupt log lines: {s['corrupt_log_lines']})",
        f"  unresolved records            : {s['unresolved']}",
        f"  entries in the new registry   : {report['v2_registry_entries']}",
        "",
        "Documents (the app cannot see any of them until they are explicitly migrated):",
    ]

    for d in report["legacy_registry"]["documents"]:
        vectors = d.get("vectors")
        extra = "" if vectors is None else f"  vectors: {vectors['points']} ({vectors['without_owner_key']} without owner_key)"
        lines.append(
            f"  - {d['name']}: {d['status']}, recorded owner={d['recorded_owner'] or '?'} ({d['kind']}),"
            f" pdf={'yes' if d['pdf_present'] else 'NO'}, bm25={'yes' if d['bm25_present'] else 'NO'}{extra}"
        )

    if report["unresolved"]:
        lines += ["", "UNRESOLVED (ownership cannot be established; nothing was guessed):"]
        lines += [f"  - {item}" for item in report["unresolved"]]

    lines += ["", "No file was changed. Migration is not part of this tool."]

    return "\n".join(lines)


def main(argv=None) -> int:

    parser = argparse.ArgumentParser(description="Read-only preview of the pre-ownership storage layout.")
    parser.add_argument("--storage", help="storage folder (default: STORAGE_DIR from the settings)")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    parser.add_argument("--check-vectors", action="store_true", help="count Qdrant points without owner_key (reads Qdrant)")
    args = parser.parse_args(argv)

    from app.core.config import settings

    root = args.storage or settings.STORAGE_DIR

    vectors = None

    if args.check_vectors:
        from app.api.dependencies.qdrant import qdrant_client

        registry, _ = _json(os.path.join(root, "document_registry.json"))
        vectors = check_vectors(qdrant_client, settings.COLLECTION_NAME, sorted(registry or {}))

    report = build_report(root, vectors)

    print(json.dumps(report, indent=2) if args.json else render(report))

    return 0


if __name__ == "__main__":
    sys.exit(main())
