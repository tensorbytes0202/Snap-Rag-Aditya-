"""Phase 3: every persistent service goes through the object store.

Covers the storage building blocks (JSON documents, usage counters), the chat
and memory logs, snapshot integrity, documents and retrieval, owner isolation,
failure handling and the read-only legacy preview.
"""

import hashlib
import json
import os
import threading

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.identity import owner_key
from app.core.security import get_current_user_id
from app.services import (
    answering,
    bm_25_service,
    document_registry,
    document_service,
    memory_retriever,
    query_service,
    query_runner,
    query_stream,
    rate_limiter,
    session_store,
    snapshot_store,
)
from app.services.abrag import Attempt
from app.services.document_paths import bm25_index_key, raw_pdf_key
from app.services.snapshot_engine import create_snapshot
from app.storage import (
    LocalStore,
    StorageCorrupted,
    StorageDenied,
    StorageUnavailable,
    get_chat_store,
    get_store,
    integrity,
    jsonl,
)
from app.storage.jsonobj import read_json, update_json
from app.tools import legacy_preview

import main

from conftest import snapshot_json


A, B = owner_key("alice"), owner_key("bob")


class CommitsThenFails:
    """A store whose put is applied but whose reply is lost, `failures` times."""

    def __init__(self, inner, failures=1):
        self.inner, self.failures = inner, failures

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def put(self, key, data, **kwargs):
        etag = self.inner.put(key, data, **kwargs)
        if self.failures:
            self.failures -= 1
            raise StorageUnavailable("timeout after the write")
        return etag


class Down:
    """A store that is not reachable."""

    def __getattr__(self, name):
        def fail(*args, **kwargs):
            raise StorageUnavailable("down")
        return fail


def tree(root):
    """{relative path: sha256} of every file under root."""

    found = {}
    for folder, _, names in os.walk(root):
        for name in names:
            path = os.path.join(folder, name)
            found[os.path.relpath(path, root)] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return found


# ==========================================================
# JSON documents and counters
# ==========================================================

def test_json_documents_are_updated_with_compare_and_swap(tmp_path):
    store = LocalStore(str(tmp_path))

    def bump(data):
        data["n"] = data.get("n", 0) + 1

    threads = [threading.Thread(target=lambda: [update_json(store, "c.json", bump) for _ in range(20)])
               for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert read_json(store, "c.json")["n"] == 80


def test_a_missing_document_is_the_default_but_a_damaged_one_is_an_error(tmp_path):
    store = LocalStore(str(tmp_path))

    assert read_json(store, "x.json") == {}

    store.put("x.json", b"{not json")

    with pytest.raises(StorageCorrupted):
        read_json(store, "x.json")

    with pytest.raises(StorageCorrupted):
        update_json(store, "x.json", lambda d: None)

    assert store.get("x.json").data == b"{not json"          # never overwritten by a default


def test_an_unreachable_store_is_not_an_empty_document():
    with pytest.raises(StorageUnavailable):
        read_json(Down(), "x.json")


def test_a_change_with_an_operation_id_is_not_applied_twice_after_a_lost_reply(tmp_path):
    inner = LocalStore(str(tmp_path))

    def bump(data):
        data["n"] = data.get("n", 0) + 1
        return data["n"]

    result = update_json(CommitsThenFails(inner), "c.json", bump, op_id="op-1", sleep=lambda s: None)

    assert result == 1 and read_json(inner, "c.json")["n"] == 1


def test_guest_quota_is_exact_under_concurrency(monkeypatch):
    monkeypatch.setattr(settings, "GUEST_QUERY_LIMIT", 7)
    results = []

    def take():
        try:
            rate_limiter.consume("guest-1", "queries")
            results.append("ok")
        except rate_limiter.QuotaExceeded:
            results.append("denied")

    threads = [threading.Thread(target=take) for _ in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    assert results.count("ok") == 7 and results.count("denied") == 13
    assert rate_limiter.usage("guest-1")["queries_used"] == 7


def test_a_lost_reply_does_not_charge_a_guest_twice(monkeypatch, tmp_storage):
    monkeypatch.setattr(rate_limiter, "get_store", lambda: CommitsThenFails(LocalStore(str(tmp_storage))))

    rate_limiter.consume("guest-1", "queries")

    assert read_json(LocalStore(str(tmp_storage)), "usage.json")["users"]["guest-1"]["queries"] == 1


def test_a_failing_store_never_looks_like_a_fresh_quota(monkeypatch):
    monkeypatch.setattr(rate_limiter, "get_store", lambda: Down())

    with pytest.raises(StorageUnavailable):
        rate_limiter.consume("guest-1", "queries")


def test_permission_errors_are_reported_as_denied_not_missing(tmp_path, monkeypatch):
    store = LocalStore(str(tmp_path))
    store.put("a/b", b"x")

    def refuse(*args, **kwargs):
        raise PermissionError("no")

    monkeypatch.setattr("app.storage.local.open", refuse, raising=False)

    with pytest.raises(StorageDenied):
        store.get("a/b")

    with pytest.raises(StorageDenied):
        store.put("a/c", b"y")


# ==========================================================
# Chat logs
# ==========================================================

def test_a_log_written_before_event_ids_is_read_and_extended_in_place(tmp_storage):
    user = "dev-user"
    chat = "a" * 32
    old = b'{"turn": 1, "ts": 1.5, "question": "q1", "answer": "caf\xc3\xa9"}\n{"turn": 2, "ts": 2.5, "question": "q2", "answer": "a2"}\n'
    path = tmp_storage / "chats" / owner_key(user) / f"{chat}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(old)

    assert [t["question"] for t in session_store.get_turns(user, chat)] == ["q1", "q2"]
    assert session_store.chat_exists(user, chat)
    assert session_store.list_chats(user)[0]["title"] == "q1"

    turn = session_store.append_turn(user, chat, "q3", "a3", document="d.pdf")

    assert turn["turn"] == 3 and "eid" in turn
    assert path.read_bytes().startswith(old)                       # old lines byte for byte
    assert [t["turn"] for t in session_store.get_turns(user, chat)] == [1, 2, 3]


def test_turn_order_timestamps_and_fields_are_kept(chat_factory):
    user, chat = chat_factory([("q1", "a1"), ("q2", "a2"), ("q3", "a3")], document="d.pdf")

    turns = session_store.get_turns(user, chat)

    assert [t["turn"] for t in turns] == [1, 2, 3]
    assert [t["ts"] for t in turns] == sorted(t["ts"] for t in turns)
    assert all(t["document"] == "d.pdf" and t["eid"] for t in turns)
    assert len({t["eid"] for t in turns}) == 3


def test_a_lost_reply_does_not_duplicate_a_turn(chat_factory, monkeypatch, tmp_storage):
    user, chat = chat_factory([("q1", "a1")])
    monkeypatch.setattr(session_store, "get_chat_store", lambda: CommitsThenFails(LocalStore(str(tmp_storage))))
    monkeypatch.setattr(jsonl.time, "sleep", lambda s: None)

    session_store.append_turn(user, chat, "q2", "a2")

    records = jsonl.read_records(LocalStore(str(tmp_storage)), session_store.chat_key(user, chat))

    assert [t["question"] for t in records] == ["q1", "q2"]


def test_concurrent_turns_are_all_kept_in_order(chat_factory):
    user, chat = chat_factory([])

    def writer(n):
        for i in range(5):
            session_store.append_turn(user, chat, f"q{n}-{i}", "a")

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]

    turns = session_store.get_turns(user, chat)

    assert [t["turn"] for t in turns] == list(range(1, 21))
    assert len({t["question"] for t in turns}) == 20


def test_a_corrupt_line_is_reported_not_silently_dropped(chat_factory, caplog, tmp_storage):
    user, chat = chat_factory([("q1", "a1"), ("q2", "a2")])
    key = session_store.chat_key(user, chat)
    store = get_chat_store()
    lines = store.get(key).data.split(b"\n")
    store.put(key, b"\n".join([lines[0], b"{this is damaged", lines[1], b""]))

    with caplog.at_level("WARNING"):
        turns = session_store.get_turns(user, chat)

    assert [t["question"] for t in turns] == ["q1", "q2"]             # the good records survive
    assert "unreadable line" in caplog.text and "[2]" in caplog.text    # the damage is reported, by line number
    assert "damaged" not in caplog.text                                 # but its content is not logged

    with pytest.raises(StorageCorrupted):
        jsonl.read_records(store, key, strict=True)

    report = jsonl.inspect_log(store, key)
    assert report["problems"] == [{"line": 2, "kind": "corrupt"}] and report["records"] == 2


def test_a_truncated_last_line_is_called_a_truncated_tail():
    records, problems = jsonl.parse_log(b'{"a": 1}\n{"a": 2')

    assert records == [{"a": 1}] and problems == [{"line": 2, "kind": "truncated_tail"}]


def test_a_failing_store_is_never_an_empty_conversation(chat_factory, monkeypatch):
    user, chat = chat_factory([("q1", "a1")])

    monkeypatch.setattr(session_store, "get_chat_store", lambda: Down())

    for call in (lambda: session_store.get_turns(user, chat),
                 lambda: session_store.chat_exists(user, chat),
                 lambda: session_store.list_chats(user),
                 lambda: session_store.append_turn(user, chat, "q", "a")):
        with pytest.raises(StorageUnavailable):
            call()


def test_the_routes_report_a_failing_or_damaged_store(monkeypatch):
    main.app.dependency_overrides[get_current_user_id] = lambda: "alice"
    client = TestClient(main.app, raise_server_exceptions=False)

    try:
        monkeypatch.setattr(session_store, "get_chat_store", lambda: Down())
        assert client.get("/chats").status_code == 503

        def damaged(user_id):
            raise StorageCorrupted("secret detail about alice's chat")

        monkeypatch.setattr("app.api.routes.chats.list_chats", damaged)
        response = client.get("/chats")

        assert response.status_code == 500 and "secret" not in response.text
    finally:
        main.app.dependency_overrides.clear()


def test_chats_are_private_to_their_owner_in_the_store(chat_factory):
    user, chat = chat_factory([("secret question", "secret answer")], user_id="alice")

    assert session_store.chat_key("alice", chat) != session_store.chat_key("bob", chat)
    assert session_store.get_turns("bob", chat) == []
    assert not session_store.chat_exists("bob", chat)
    assert session_store.delete_chat("bob", chat) is False
    assert session_store.list_chats("bob") == []
    assert session_store.chat_exists("alice", chat)


def test_unsafe_chat_ids_never_become_keys():
    for bad in ("../../x", "a" * 31, "A" * 32, "a/b" + "c" * 29, None, ""):
        assert session_store.chat_key("alice", bad) is None

    with pytest.raises(ValueError):
        session_store.append_turn("alice", "../x", "q", "a")


# ==========================================================
# Snapshots and memory
# ==========================================================

def build_chain(llm, fake_embed, qdrant, chat_factory, count=3):

    llm.reply("compress part of a conversation", snapshot_json(facts=[("Router-2 routes 10.0.0.0/8", 1)]))
    user, chat = chat_factory([(f"q{i}", f"a{i}") for i in range(1, 2 * count + 1)], document="d.pdf")
    turns = session_store.get_turns(user, chat)

    snapshots = []

    for i in range(count):
        snapshots.append(create_snapshot(user, chat, turns[2 * i:2 * i + 2], list(snapshots), {"trigger": "t"}))

    return user, chat, snapshots


def test_the_engines_hashes_agree_with_the_independent_verifier(llm, fake_embed, qdrant, chat_factory):
    user, chat, snapshots = build_chain(llm, fake_embed, qdrant, chat_factory)

    for snapshot in snapshots:
        assert integrity.canonical_hash(snapshot) == snapshot["state_hash"]

    assert integrity.verify_chain([(integrity.snapshot_name(s), s) for s in snapshots]) == []
    assert snapshot_store.list_snapshots(user, chat) == snapshots


def test_snapshots_survive_a_restart_and_memory_is_reconstructed(llm, fake_embed, qdrant, chat_factory, monkeypatch, tmp_storage):
    monkeypatch.setattr(settings, "MEMORY_STATE_ENABLED", False)
    llm.reply("compress part of a conversation",
              snapshot_json(facts=[("Router-2 routes 10.0.0.0/8 via 50.50.50.1", 1)], entities=[("Router-2", [1])]))
    llm.reply("rebuild conversation memory", json.dumps({"sentences": ["Router-2 routes 10.0.0.0/8 via 50.50.50.1", "Router-9 exists"]}))
    llm.reply("Check each SENTENCE", json.dumps({"checks": [{"i": 1, "source": "snapshot"}, {"i": 2, "source": "none"}]}))
    user, chat = chat_factory([("What does Router-2 route?", "Router-2 routes 10.0.0.0/8 via 50.50.50.1")] * 2, document="d.pdf")
    create_snapshot(user, chat, session_store.get_turns(user, chat), [], {})

    # "Restart": nothing is kept in the process, so a brand-new store on the
    # same folder must see exactly the same memory.
    fresh = LocalStore(str(tmp_storage))
    monkeypatch.setattr(snapshot_store, "get_chat_store", lambda: fresh)
    monkeypatch.setattr(session_store, "get_chat_store", lambda: fresh)

    memory = memory_retriever.finalize_memory(
        memory_retriever.recall_memory(user, chat, "What does Router-2 route?", "d.pdf"), "unrelated")

    assert [s["text"] for s in memory["sentences"]] == ["Router-2 routes 10.0.0.0/8 via 50.50.50.1"]
    assert memory["dropped_unverified"] == 1


def _snapshot_file(tmp_storage, user, chat, seq):
    folder = tmp_storage / "memory" / owner_key(user) / chat
    return next(p for p in sorted(folder.iterdir()) if p.name.startswith(f"snapshot_{seq:03d}_"))


def test_a_tampered_snapshot_is_detected(llm, fake_embed, qdrant, chat_factory, tmp_storage, monkeypatch):
    user, chat, snapshots = build_chain(llm, fake_embed, qdrant, chat_factory)
    path = _snapshot_file(tmp_storage, user, chat, 2)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["facets"]["facts"].append({"text": "injected after the fact", "turn": 3})
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    with pytest.raises(StorageCorrupted, match="state_hash"):
        snapshot_store.list_snapshots(user, chat)

    monkeypatch.setattr(settings, "SNAPSHOT_VERIFY_ON_READ", False)
    assert len(snapshot_store.list_snapshots(user, chat)) == 3         # the switch is honoured, the damage is still there


def test_a_corrupt_snapshot_file_is_an_error_not_a_gap(llm, fake_embed, qdrant, chat_factory, tmp_storage):
    user, chat, _ = build_chain(llm, fake_embed, qdrant, chat_factory)
    _snapshot_file(tmp_storage, user, chat, 3).write_text("{broken", encoding="utf-8")

    with pytest.raises(StorageCorrupted, match="not valid JSON"):
        snapshot_store.list_snapshots(user, chat)


def test_a_missing_parent_is_detected(llm, fake_embed, qdrant, chat_factory, tmp_storage):
    user, chat, _ = build_chain(llm, fake_embed, qdrant, chat_factory)
    _snapshot_file(tmp_storage, user, chat, 2).unlink()

    with pytest.raises(StorageCorrupted, match="missing or duplicated|parent"):
        snapshot_store.list_snapshots(user, chat)


def test_a_snapshot_that_does_not_extend_the_chain_is_refused(llm, fake_embed, qdrant, chat_factory, tmp_storage):
    user, chat, snapshots = build_chain(llm, fake_embed, qdrant, chat_factory, count=2)

    orphan = {k: snapshots[1][k] for k in ("seq", "from_turn", "to_turn", "prev_hash", "facets")}
    orphan.update(seq=4, prev_hash="0" * 64)
    orphan["state_hash"] = integrity.canonical_hash(orphan)

    with pytest.raises(StorageCorrupted):
        snapshot_store.save_snapshot(user, chat, orphan)

    wrong_hash = {**orphan, "seq": 3, "prev_hash": snapshots[1]["state_hash"], "state_hash": "f" * 64}

    with pytest.raises(StorageCorrupted, match="state_hash"):
        snapshot_store.save_snapshot(user, chat, wrong_hash)

    assert len(snapshot_store.list_snapshots(user, chat)) == 2


def test_an_existing_snapshot_is_never_overwritten(llm, fake_embed, qdrant, chat_factory, tmp_storage):
    user, chat, snapshots = build_chain(llm, fake_embed, qdrant, chat_factory, count=1)
    path = _snapshot_file(tmp_storage, user, chat, 1)
    before = path.read_bytes()

    snapshot_store.save_snapshot(user, chat, snapshots[0])                        # the same: nothing changes
    with pytest.raises(StorageCorrupted):
        snapshot_store.save_snapshot(user, chat, {**snapshots[0], "meta": {"x": 1}})   # another: refused

    assert path.read_bytes() == before


def test_an_interrupted_write_leaves_no_visible_snapshot(llm, fake_embed, qdrant, chat_factory, tmp_storage):
    user, chat, _ = build_chain(llm, fake_embed, qdrant, chat_factory, count=2)
    folder = tmp_storage / "memory" / owner_key(user) / chat
    (folder / ".tmp-deadbeef").write_bytes(b'{"seq": 3, "half writ')          # a write that died halfway

    assert len(snapshot_store.list_snapshots(user, chat)) == 2
    assert [o.key for o in get_chat_store().list(f"memory/{owner_key(user)}/{chat}/") if ".tmp-" in o.key] == []


def test_snapshots_cqm_and_state_are_private_to_their_owner(llm, fake_embed, qdrant, chat_factory):
    user, chat, _ = build_chain(llm, fake_embed, qdrant, chat_factory, count=1)
    snapshot_store.append_cqm(user, chat, {"turn": 1, "cis": 0.9})
    snapshot_store.append_state_version(user, chat, {"version": 1, "items": []})

    assert len(snapshot_store.list_snapshots(user, chat)) == 1
    assert snapshot_store.read_cqm(user, chat)[0]["cis"] == 0.9
    assert snapshot_store.read_state_versions(user, chat)[0]["version"] == 1

    assert snapshot_store.list_snapshots("mallory", chat) == []
    assert snapshot_store.read_cqm("mallory", chat) == []
    assert snapshot_store.read_state_versions("mallory", chat) == []

    snapshot_store.delete_chat_memory("mallory", chat)                             # touches only mallory's prefix
    assert len(snapshot_store.list_snapshots(user, chat)) == 1

    snapshot_store.delete_chat_memory(user, chat)
    assert snapshot_store.list_snapshots(user, chat) == [] and snapshot_store.read_cqm(user, chat) == []


def test_verifier_messages_carry_no_snapshot_content():
    snapshot = {"seq": 1, "from_turn": 1, "to_turn": 2, "prev_hash": None,
                "facets": {"facts": [{"text": "TOP SECRET"}]}, "state_hash": "0" * 64}

    problems = integrity.verify_chain([("snapshot_001_000000000000.json", snapshot)])

    assert problems and "TOP SECRET" not in " ".join(problems)


# ==========================================================
# Documents, retrieval and the API
# ==========================================================

FILLER = " lorem ipsum dolor sit amet" * 120


@pytest.fixture
def ingest(monkeypatch, qdrant_docs, fake_embed):
    """ingest_document with only PDF text extraction and the Redis cache
    stubbed: chunking, embedding, vectors, BM25, registry and the PDF store are
    real (the embedding model and Qdrant are the test doubles)."""

    monkeypatch.setattr(document_service, "extract_pdf_data", lambda path: {
        "total_pages": 1,
        "pages": [{"page_number": 1, "text": open(path, "rb").read().decode().split("\n", 1)[1]}],
    })
    monkeypatch.setattr(document_service, "clear_all_cache", lambda: None)

    def run(user, filename, text):
        return document_service.ingest_document(content=f"%PDF-1.4\n{text}".encode(), filename=filename, uploaded_by=user)

    return run


def test_an_uploaded_pdf_is_stored_indexed_registered_and_survives_a_restart(ingest, tmp_storage, monkeypatch):
    ingest("alice", "Q3 report (final).pdf", "alice quarterly revenue." + FILLER)

    # Everything is in the store, under alice's own prefix.
    stored = {o.key for o in get_store().list(f"documents/{A}/")}
    assert any(k.endswith("/source.pdf") for k in stored) and any(k.endswith("/bm25.pkl") for k in stored)
    assert not [k for k in stored if "staged" in k], "a staged index was left behind"
    assert get_store().list(f"documents/{B}/") == []

    # "Restart": a brand-new store over the same folder still finds all of it.
    fresh = LocalStore(str(tmp_storage))
    monkeypatch.setattr("app.services.document_registry.get_store", lambda: fresh)
    monkeypatch.setattr("app.services.bm25_index.get_store", lambda: fresh)
    monkeypatch.setattr("app.api.routes.upload.get_store", lambda: fresh)

    assert document_registry.is_document_indexed("alice", "Q3 report (final).pdf")
    assert [d["name"] for d in document_registry.get_documents("alice")] == ["Q3 report (final).pdf"]
    assert bm_25_service.bm25_search("quarterly", "Q3 report (final).pdf", owner_key=A)

    main.app.dependency_overrides[get_current_user_id] = lambda: "alice"
    try:
        response = TestClient(main.app).get("/documents/Q3 report (final).pdf/file")
    finally:
        main.app.dependency_overrides.clear()

    assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
    assert b"alice quarterly revenue." in response.content


def test_a_failed_reindex_leaves_the_old_pdf_and_index_in_place(ingest, qdrant_docs, monkeypatch):
    ingest("alice", "r.pdf", "first version quarterly." + FILLER)
    before = {o.key: o.etag for o in get_store().list(f"documents/{A}/")}

    def boom(*args, **kwargs):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(document_service, "store_embeddings", boom)

    with pytest.raises(RuntimeError):
        ingest("alice", "r.pdf", "second version." + FILLER)

    assert {o.key: o.etag for o in get_store().list(f"documents/{A}/")} == before      # no staged leftovers either


def test_unreadable_bm25_index_is_an_error_not_no_results(ingest):
    ingest("alice", "r.pdf", "quarterly numbers." + FILLER)
    get_store().put(bm25_index_key(A, "r.pdf"), b"not a pickle")

    with pytest.raises(StorageCorrupted):
        bm_25_service.bm25_search("quarterly", "r.pdf", owner_key=A)


def test_the_whole_retrieval_runs_on_stored_data_and_stays_inside_the_owner(ingest, monkeypatch):
    ingest("alice", "report.pdf", "Alice quarterly revenue grew." + FILLER)
    ingest("bob", "report.pdf", "Bob holiday itinerary booked." + FILLER)

    monkeypatch.setattr(query_runner, "run_retrieval_pipeline", lambda q, force_hyde=False: {
        "query_type": "FACTUAL", "subqueries": [q], "hyde": None,
        "metadata": {"document_name": None, "page": None},
        "config": {"dense_top_k": 10, "bm25_top_k": 10, "passages": 3},
    })

    def rerank(query, chunks):                                     # the cross-encoder model, as a word-overlap score
        words = set(query.lower().split())
        scored = [{**c, "rerank_score": float(len(words & set(c["text"].lower().split())))} for c in chunks]
        return sorted(scored, key=lambda c: c["rerank_score"], reverse=True)

    monkeypatch.setattr(query_runner, "rerank_chunks", rerank)

    mine = query_runner.run_retrieval("quarterly revenue", "report.pdf", owner_key=A)

    assert mine.results, "dense retrieval found nothing"
    assert mine.bm25_chunks, "BM25 found nothing"
    assert mine.hybrid_chunks and mine.ranked_chunks                # RRF and the rerank ran
    assert all(c["document"] == "report.pdf" for c in mine.ranked_chunks)
    assert "Alice quarterly" in mine.top_context and "Bob" not in mine.top_context
    assert mine.sources and mine.sources[0]["document"] == "report.pdf" and mine.sources[0]["page"] == 1

    from app.services.retrieval_pipeline import build_citations
    assert build_citations(mine.sources)[0]["document"] == "report.pdf"

    theirs = query_runner.run_retrieval("quarterly revenue", "report.pdf", owner_key=B)

    assert "Alice" not in theirs.top_context and "Alice" not in " ".join(c["text"] for c in theirs.results)

    nobody = query_runner.run_retrieval("quarterly revenue", "report.pdf", owner_key=owner_key("carol"))

    assert nobody.results == [] and nobody.bm25_chunks == []

    answer_contexts = []
    stream_contexts = []

    def generate(question, context, *args):
        answer_contexts.append(context)
        return "The answer."

    def check(question, answer, found, memory, strategy):
        return Attempt(
            strategy,
            answer,
            {"supported": True, "complete": True, "confidence": 0.95},
            0.95,
            found,
            {"model": 0.95},
        )

    monkeypatch.setattr(answering, "generate_answer", generate)
    monkeypatch.setattr(answering, "check_answer", check)
    monkeypatch.setattr(query_service, "get_cache", lambda key: None)
    monkeypatch.setattr(query_service, "set_cache", lambda *args: None)
    monkeypatch.setattr(query_stream, "stream_answer", lambda question, context, *args: (
        stream_contexts.append(context) or iter(["The answer."])
    ))
    monkeypatch.setattr(query_stream, "check_answer", check)

    active_user = ["alice"]
    main.app.dependency_overrides[get_current_user_id] = lambda: active_user[0]
    try:
        with TestClient(main.app) as client:
            for user in ("alice", "bob"):
                active_user[0] = user
                batch = client.post("/query", json={"question": "quarterly revenue"})
                streamed = client.post("/query/stream", json={"question": "quarterly revenue"})

                assert batch.status_code == 200 and batch.json()["answer"] == "The answer."
                assert streamed.status_code == 200 and '"type": "verification"' in streamed.text
    finally:
        main.app.dependency_overrides.pop(get_current_user_id, None)

    for contexts, own, other in (
        (answer_contexts, "Alice quarterly", "Bob holiday"),
        (stream_contexts, "Alice quarterly", "Bob holiday"),
    ):
        assert len(contexts) == 2
        assert own in contexts[0] and other not in contexts[0]
        assert own not in contexts[1] and other in contexts[1]


def test_one_user_cannot_reach_another_users_objects_through_the_store_layout(ingest):
    ingest("alice", "report.pdf", "alice only." + FILLER)

    assert get_store().get(raw_pdf_key(A, "report.pdf")) is not None
    assert get_store().get(raw_pdf_key(B, "report.pdf")) is None
    assert get_store().get(bm25_index_key(B, "report.pdf")) is None
    assert bm_25_service.bm25_search("alice", "report.pdf", owner_key=B) == []

    with pytest.raises(ValueError):
        raw_pdf_key(None, "report.pdf")

    with pytest.raises(ValueError):
        bm_25_service.bm25_search("alice", "report.pdf", owner_key="")


def test_invalid_object_keys_are_rejected_by_the_store(tmp_path):
    store = LocalStore(str(tmp_path))

    for key in ("../x", "a//b", "a/../b", "", "/etc/passwd", "a\\b"):
        with pytest.raises(Exception) as caught:
            store.put(key, b"x")
        assert type(caught.value).__name__ == "InvalidKey"


# ==========================================================
# Legacy compatibility
# ==========================================================

LEGACY_ENTRY = {"pages": 2, "chunks": 5}


@pytest.fixture
def legacy(tmp_storage):
    """A storage folder as the previous version left it."""

    registry = {
        "dev.pdf": {**LEGACY_ENTRY, "uploaded_by": "dev-user"},
        "guest.pdf": {**LEGACY_ENTRY, "uploaded_by": "guest-abc"},
        "web.pdf": {**LEGACY_ENTRY, "uploaded_by": "cmwebuser123"},
        "mystery.pdf": LEGACY_ENTRY,                                           # no owner recorded
    }

    files = {
        "document_registry.json": json.dumps(registry, indent=4).encode(),
        "active_documents.json": json.dumps({"dev-user": "dev.pdf"}).encode(),
        "usage.json": json.dumps({"users": {"guest-abc": {"queries": 2}}, "ip_sessions": {}}).encode(),
        "raw/dev.pdf": b"%PDF-1.4 dev",
        "raw/guest.pdf": b"%PDF-1.4 guest",
        "raw/web.pdf": b"%PDF-1.4 web",
        "raw/stray.pdf": b"%PDF-1.4 nobody listed me",
        "bm25_indexes/dev.pdf.pkl": b"pickle-dev",
    }

    chat = "b" * 32
    files[f"chats/{owner_key('dev-user')}/{chat}.jsonl"] = b'{"turn": 1, "question": "old q", "answer": "old a"}\n'
    files[f"chats/{'f' * 16}/{'c' * 32}.jsonl"] = b'{"turn": 1, "question": "whose?", "answer": "?"}\n'      # owner nobody knows

    body = {"seq": 1, "from_turn": 1, "to_turn": 2, "prev_hash": None, "facets": {"facts": []}}
    snapshot = {**body, "state_hash": hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
                "created_at": "2025-01-01T00:00:00+00:00", "meta": {}}
    name = f"snapshot_001_{snapshot['state_hash'][:12]}.json"
    files[f"memory/{owner_key('dev-user')}/{chat}/{name}"] = json.dumps(snapshot, indent=2).encode()
    files[f"memory/{owner_key('dev-user')}/{chat}/cqm.jsonl"] = b'{"turn": 1, "cis": 0.8}\n'

    for rel, data in files.items():
        target = tmp_storage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    return {"root": tmp_storage, "chat": chat, "before": tree(tmp_storage)}


def test_legacy_data_is_invisible_to_the_app_and_unresolved_records_stay_closed(legacy):
    for user in ("dev-user", "guest-abc", "cmwebuser123", "someone-else"):
        assert document_registry.get_documents(user) == []
        assert document_registry.get_active_document(user) is None
        assert not document_registry.is_document_indexed(user, "dev.pdf")

    assert bm_25_service.bm25_search("dev", "dev.pdf", owner_key=owner_key("dev-user")) == []

    main.app.dependency_overrides[get_current_user_id] = lambda: "dev-user"
    try:
        client = TestClient(main.app)
        assert client.get("/documents").json()["documents"] == []
        assert client.get("/documents/dev.pdf/file").status_code == 404
    finally:
        main.app.dependency_overrides.clear()


def test_legacy_chats_and_memory_are_read_in_place_by_their_owner_only(legacy):
    chat = legacy["chat"]

    assert [t["question"] for t in session_store.get_turns("dev-user", chat)] == ["old q"]
    assert len(snapshot_store.list_snapshots("dev-user", chat)) == 1
    assert snapshot_store.read_cqm("dev-user", chat)[0]["cis"] == 0.8

    assert session_store.get_turns("someone-else", chat) == []
    assert snapshot_store.list_snapshots("someone-else", chat) == []


def test_ordinary_operation_leaves_every_legacy_file_byte_for_byte(legacy, ingest, chat_factory):
    ingest("alice", "new.pdf", "fresh upload." + FILLER)
    chat_factory([("q", "a")], user_id="alice")
    document_registry.register_document("carol", "c.pdf", pages=1, chunks=1)
    document_registry.set_active_document("carol", "c.pdf")
    document_registry.remove_document("carol", "c.pdf")

    after = tree(legacy["root"])

    for path, digest in legacy["before"].items():
        assert after.get(path) == digest, f"{path} was changed"


def test_the_preview_reads_everything_and_changes_nothing(legacy, capsys):
    report = legacy_preview.build_report(str(legacy["root"]))

    kinds = {d["name"]: (d["kind"], d["status"]) for d in report["legacy_registry"]["documents"]}

    assert kinds == {
        "dev.pdf": ("dev", "ownership_recorded_not_applied"),
        "guest.pdf": ("guest", "ownership_recorded_not_applied"),
        "web.pdf": ("user", "ownership_recorded_not_applied"),
        "mystery.pdf": ("unknown", "UNRESOLVED"),
    }
    assert "document mystery.pdf" in report["unresolved"]
    assert "file raw/stray.pdf" in report["unresolved"]
    assert [c["status"] for c in report["chats"] if c["owner_key"] == "f" * 16] == ["UNRESOLVED"]
    assert report["memory"][0]["snapshots"] == 1 and report["memory"][0]["chain_problems"] == []
    assert report["v2_registry_entries"] == 0
    assert all("principal" in c for c in report["chats"])

    assert legacy_preview.main(["--storage", str(legacy["root"]), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["unresolved"] == report["summary"]["unresolved"]
    assert "UNRESOLVED" in legacy_preview.render(report)

    assert tree(legacy["root"]) == legacy["before"]


def test_the_preview_does_not_assign_owners_or_merge_users(legacy):
    report = legacy_preview.build_report(str(legacy["root"]))

    docs = {d["name"]: d for d in report["legacy_registry"]["documents"]}

    assert docs["mystery.pdf"]["recorded_owner"] is None and docs["mystery.pdf"]["owner_key"] is None
    assert len({d["owner_key"] for d in docs.values() if d["owner_key"]}) == 3          # three owners, kept apart


def test_the_preview_flags_a_broken_snapshot_chain(legacy):
    path = next((legacy["root"] / "memory").rglob("snapshot_001_*.json"))
    path.write_text(path.read_text().replace('"facts": []', '"facts": [{"text": "x"}]'), encoding="utf-8")

    report = legacy_preview.build_report(str(legacy["root"]))

    assert report["summary"]["snapshot_chain_problems"] == 1


def test_vector_check_counts_points_without_an_owner_key():
    seen = []

    class Client:
        def count(self, collection_name, count_filter, exact):
            seen.append(count_filter)
            return type("N", (), {"count": 10 if len(count_filter.must) == 1 else 4})()

    result = legacy_preview.check_vectors(Client(), "c", ["a.pdf"])

    assert result == {"a.pdf": {"points": 10, "without_owner_key": 4}}
    assert len(seen) == 2 and len(seen[1].must) == 2


def test_the_application_has_no_automatic_migration():
    import inspect
    import app.core.lifespan as lifespan

    source = inspect.getsource(lifespan)

    assert "legacy" not in source and "migrat" not in source.lower()
