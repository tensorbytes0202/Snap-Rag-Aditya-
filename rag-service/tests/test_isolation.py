"""User-scoped document identity.

A document is (owner, filename). Two users can each hold a "report.pdf" and
neither can see, search, replace, preview or delete the other's: not in the
registry, the vectors, the BM25 index, the PDF store, the active-document
pointer or the answer cache.
"""


import pytest
from fastapi.testclient import TestClient

from app.api.routes import upload as upload_routes
from app.core.identity import owner_key, require_owner_key
from app.core.security import get_current_user_id
from app.repositories import vector_repository as vectors
from app.services import (
    bm_25_service,
    document_registry,
    document_service,
    pdf_service,
    query_runner,
    query_service,
)
from app.services.document_paths import bm25_index_key, raw_pdf_key
from app.storage import get_store

import main


ALICE, BOB = "alice", "bob"
A, B = owner_key(ALICE), owner_key(BOB)


def chunk(text, document="report.pdf", page=1):
    return {"text": text, "parent_text": f"parent of {text}", "parent_id": f"{document}_p{page}", "child_id": text,
            "document": document, "page": page}


def index(owner, texts, document="report.pdf", pre_existing=False):
    chunks = [chunk(t, document) for t in texts]
    vectors.store_embeddings(chunks, [[1.0, 0.0, 0.0]] * len(chunks), document, pre_existing, owner_key=owner)


# ==========================================================
# identity
# ==========================================================

def test_owner_keys_are_stable_distinct_and_safe():
    assert owner_key("alice") == owner_key("alice") != owner_key("bob")
    assert len(owner_key("x")) == 16 and owner_key("../../etc") == owner_key("../../etc")
    assert "/" not in owner_key("a/b")


@pytest.mark.parametrize("bad", [None, "", "abc", "A" * 16, "../../etc/pwd1", "g" * 16, "a" * 17, 5])
def test_a_missing_or_malformed_owner_key_is_refused(bad):
    with pytest.raises(ValueError):
        require_owner_key(bad)


# ==========================================================
# vectors
# ==========================================================

def test_every_vector_stored_carries_its_owner(qdrant_docs):
    index(A, ["alpha"])

    assert all(p["owner_key"] == A for _, p in qdrant_docs.points.values())


def test_two_users_can_index_the_same_filename_and_each_searches_only_their_own(qdrant_docs):
    index(A, ["alice text"])
    index(B, ["bob text"])

    mine = vectors.search_similar_chunks([1.0, 0.0, 0.0], document_name="report.pdf", owner_key=A)
    theirs = vectors.search_similar_chunks([1.0, 0.0, 0.0], document_name="report.pdf", owner_key=B)

    assert [h.payload["text"] for h in mine] == ["alice text"]
    assert [h.payload["text"] for h in theirs] == ["bob text"]


def test_a_search_without_a_document_filter_still_never_leaves_the_owner(qdrant_docs):
    index(A, ["alice text"], "a.pdf")
    index(B, ["bob text"], "b.pdf")

    hits = vectors.search_similar_chunks([1.0, 0.0, 0.0], owner_key=A)

    assert [h.payload["text"] for h in hits] == ["alice text"]


def test_page_texts_are_scoped(qdrant_docs):
    index(A, ["alice text"])
    index(B, ["bob text"])

    assert vectors.get_page_texts("report.pdf", [1], owner_key=A) == {1: "parent of alice text"}
    assert vectors.get_page_texts("report.pdf", [1], owner_key=B) == {1: "parent of bob text"}


def test_deleting_my_document_leaves_the_other_users_same_named_one(qdrant_docs):
    index(A, ["alice text"])
    index(B, ["bob text"])

    vectors.delete_document_vectors("report.pdf", owner_key=A)

    assert qdrant_docs.texts(A, "report.pdf") == []
    assert qdrant_docs.texts(B, "report.pdf") == ["bob text"]


def test_re_uploading_replaces_only_my_vectors(qdrant_docs):
    index(A, ["old alice"])
    index(B, ["bob text"])

    index(A, ["new alice"], pre_existing=True)

    assert qdrant_docs.texts(A, "report.pdf") == ["new alice"]
    assert qdrant_docs.texts(B, "report.pdf") == ["bob text"]


def test_every_qdrant_operation_is_filtered_by_owner(qdrant_docs):
    index(A, ["x"])
    index(A, ["y"], pre_existing=True)        # exercises the swap's delete/count filters
    vectors.search_similar_chunks([1.0, 0.0, 0.0], document_name="report.pdf", page=1, owner_key=A)
    vectors.search_similar_chunks([1.0, 0.0, 0.0], owner_key=A)
    vectors.get_page_texts("report.pdf", [1], owner_key=A)
    vectors.delete_document_vectors("report.pdf", owner_key=A)

    assert {op for op, _ in qdrant_docs.filters} == {"search", "scroll", "delete"}

    for operation, flt in qdrant_docs.filters:
        assert flt is not None, operation
        owners = [c.match.value for c in flt.must if c.key == "owner_key"]
        assert owners == [A], f"{operation} is not scoped to its owner"


def test_the_swap_recovery_checks_are_scoped_to_the_owner_too(qdrant_docs, monkeypatch):
    """When removing the previous vectors fails, the code counts what is left
    and may roll back: both must stay inside the owner's own points."""

    index(A, ["old alice"])
    index(B, ["bob text"])

    real_delete, calls = qdrant_docs.delete, []

    def flaky(collection_name, points_selector):
        calls.append(1)
        if len(calls) == 1:
            qdrant_docs.filters.append(("delete", points_selector.filter))
            raise RuntimeError("timeout")
        return real_delete(collection_name, points_selector)

    qdrant_docs.delete = flaky

    with pytest.raises(RuntimeError):
        index(A, ["new alice"], pre_existing=True)

    operations = {op for op, _ in qdrant_docs.filters}

    assert "count" in operations

    for operation, flt in qdrant_docs.filters:
        assert [c.match.value for c in flt.must if c.key == "owner_key"] in ([A], [B]) or flt is None

    assert qdrant_docs.texts(B, "report.pdf") == ["bob text"]               # Bob's points untouched
    assert qdrant_docs.texts(A, "report.pdf") == ["old alice"]              # rolled back to the old document


@pytest.mark.parametrize("bad", [None, "", "not-a-key"])
def test_vector_operations_refuse_a_missing_owner(qdrant_docs, bad):
    with pytest.raises(ValueError):
        vectors.search_similar_chunks([1.0, 0.0, 0.0], owner_key=bad)

    with pytest.raises(ValueError):
        vectors.get_page_texts("report.pdf", [1], owner_key=bad)

    with pytest.raises(ValueError):
        vectors.delete_document_vectors("report.pdf", owner_key=bad)

    with pytest.raises(ValueError):
        index(bad, ["x"])

    assert qdrant_docs.points == {}


def test_the_owner_payload_is_indexed():
    assert "owner_key" in vectors.DOCUMENT_INDEXES


# ==========================================================
# registry and active document
# ==========================================================

def test_the_registry_keeps_one_entry_per_owner_and_filename():
    document_registry.register_document(ALICE, "report.pdf", pages=3, chunks=30)
    document_registry.register_document(BOB, "report.pdf", pages=9, chunks=90)

    assert document_registry.get_documents(ALICE) == [{"name": "report.pdf", "pages": 3, "chunks": 30}]
    assert document_registry.get_documents(BOB) == [{"name": "report.pdf", "pages": 9, "chunks": 90}]
    assert document_registry.is_document_indexed(ALICE, "report.pdf")
    assert not document_registry.is_document_indexed("carol", "report.pdf")


def test_removing_a_document_leaves_the_other_users_one():
    document_registry.register_document(ALICE, "report.pdf", pages=3, chunks=30)
    document_registry.register_document(BOB, "report.pdf", pages=9, chunks=90)

    assert document_registry.remove_document(ALICE, "report.pdf") is True
    assert document_registry.remove_document(ALICE, "report.pdf") is False

    assert document_registry.get_documents(ALICE) == []
    assert document_registry.is_document_indexed(BOB, "report.pdf")


def test_active_documents_are_per_user_and_must_still_exist():
    document_registry.register_document(ALICE, "report.pdf", pages=1, chunks=1)
    document_registry.register_document(BOB, "other.pdf", pages=1, chunks=1)

    assert document_registry.get_active_document(ALICE) == "report.pdf"
    assert document_registry.get_active_document(BOB) == "other.pdf"

    document_registry.set_active_document(BOB, "report.pdf")          # a name Bob does not own
    assert document_registry.get_active_document(BOB) is None


def test_the_case_conflict_check_only_looks_at_my_own_documents():
    document_registry.register_document(ALICE, "Report.pdf", pages=1, chunks=1)

    assert document_registry.find_conflicting_name(ALICE, "report.pdf") == "Report.pdf"
    assert document_registry.find_conflicting_name(BOB, "report.pdf") is None
    assert document_registry.find_conflicting_name(ALICE, "Report.pdf") is None      # a plain re-upload


def test_the_old_registry_file_is_never_touched(tmp_storage):
    old = tmp_storage / "document_registry.json"
    tmp_storage.mkdir(parents=True)
    old.write_text('{"legacy.pdf": {"pages": 1, "chunks": 1, "uploaded_by": "dev-user"}}')

    document_registry.register_document(ALICE, "report.pdf", pages=1, chunks=1)

    assert old.read_text() == '{"legacy.pdf": {"pages": 1, "chunks": 1, "uploaded_by": "dev-user"}}'
    assert document_registry.get_documents("dev-user") == []


# ==========================================================
# BM25 index and stored PDF
# ==========================================================

def bm25_chunks(owner, text):
    """The text plus filler chunks, so the keyword has a positive weight."""

    texts = [text, "filler one", "filler two", "filler three"]

    return [
        {"text": t, "document": "report.pdf", "page": 1, "parent_id": f"p{i}", "parent_text": t, "child_id": f"c{i}"}
        for i, t in enumerate(texts)
    ]


def index_bm25(owner, text):
    tmp = bm_25_service.stage_bm25_index(owner, "report.pdf", bm25_chunks(owner, text))
    bm_25_service.commit_bm25_index(tmp, owner, "report.pdf")


def test_two_users_have_separate_bm25_indexes_for_the_same_filename():
    index_bm25(A, "alpha apples")
    index_bm25(B, "bravo bananas")

    mine = bm_25_service.bm25_search("apples", "report.pdf", owner_key=A)
    other_query = bm_25_service.bm25_search("apples", "report.pdf", owner_key=B)

    assert [c["text"] for c, _ in mine] == ["alpha apples"]
    assert other_query == []                                   # Bob's index has no such word
    assert bm25_index_key(A, "report.pdf") != bm25_index_key(B, "report.pdf")


def test_a_user_without_an_index_gets_nothing_not_someone_elses():
    index_bm25(A, "alpha apples")

    assert bm_25_service.bm25_search("apples", "report.pdf", owner_key=B) == []


@pytest.mark.parametrize("name", ["../x.pdf", "a/b.pdf", "a\\b.pdf", "..", ""])
def test_document_keys_reject_unsafe_names(name):
    with pytest.raises(ValueError):
        raw_pdf_key(A, name)

    with pytest.raises(ValueError):
        bm25_index_key(A, name)


def test_document_keys_require_an_owner():
    with pytest.raises(ValueError):
        raw_pdf_key("", "a.pdf")

    with pytest.raises(ValueError):
        bm25_index_key("../..", "a.pdf")


@pytest.mark.parametrize("name", ["report.pdf", "A Suitable Boy Vikram Seth.pdf", "résumé (final) #2.pdf"])
def test_any_stored_filename_maps_to_a_valid_object_key(name):
    from app.storage.base import validate_key

    validate_key(raw_pdf_key(A, name))
    validate_key(bm25_index_key(A, name))


def test_the_same_pdf_name_is_stored_separately_per_owner():
    for owner, body in ((A, b"%PDF-1 alice"), (B, b"%PDF-1 bob")):
        tmp = pdf_service.save_pdf_to_temp(body)
        pdf_service.publish_pdf(tmp, "report.pdf", owner)

    assert get_store().get(raw_pdf_key(A, "report.pdf")).data == b"%PDF-1 alice"
    assert get_store().get(raw_pdf_key(B, "report.pdf")).data == b"%PDF-1 bob"


# ==========================================================
# the whole upload path
# ==========================================================

@pytest.fixture
def ingest(monkeypatch, qdrant_docs):
    """ingest_document with extraction, embedding and the cache stubbed; the
    page text is whatever follows the PDF header, so each upload differs."""

    monkeypatch.setattr(document_service, "extract_pdf_data", lambda path: {
        "total_pages": 1,
        "pages": [{"page_number": 1, "text": open(path, "rb").read().decode().split("\n", 1)[1]}],
    })
    monkeypatch.setattr(document_service, "generate_embeddings", lambda texts: [[1.0, 0.0, 0.0]] * len(texts))
    monkeypatch.setattr(document_service, "clear_all_cache", lambda: None)
    monkeypatch.setattr(document_service, "create_collection", lambda: None)

    def run(user, filename, text):
        return document_service.ingest_document(
            content=f"%PDF-1.4\n{text}".encode(), filename=filename, uploaded_by=user
        )

    return run


def test_two_users_upload_the_same_filename_without_conflict(ingest, qdrant_docs):
    filler = " lorem ipsum dolor sit amet" * 120

    ingest(ALICE, "report.pdf", "alice's quarterly numbers." + filler)
    ingest(BOB, "report.pdf", "bob's holiday plans." + filler)

    assert document_registry.is_document_indexed(ALICE, "report.pdf")
    assert document_registry.is_document_indexed(BOB, "report.pdf")
    assert b"alice's quarterly numbers" in get_store().get(raw_pdf_key(A, "report.pdf")).data
    assert b"bob's holiday plans" in get_store().get(raw_pdf_key(B, "report.pdf")).data

    assert "alice's quarterly numbers" in " ".join(qdrant_docs.texts(A, "report.pdf"))
    assert "alice" not in " ".join(qdrant_docs.texts(B, "report.pdf"))

    assert [c["text"] for c, _ in bm_25_service.bm25_search("quarterly", "report.pdf", owner_key=A)]
    assert bm_25_service.bm25_search("quarterly", "report.pdf", owner_key=B) == []


def test_a_user_replacing_their_document_leaves_the_other_users(ingest, qdrant_docs):
    ingest(ALICE, "report.pdf", "alice first")
    ingest(BOB, "report.pdf", "bob only")

    ingest(ALICE, "report.pdf", "alice second")

    assert "alice second" in " ".join(qdrant_docs.texts(A, "report.pdf"))
    assert "alice first" not in " ".join(qdrant_docs.texts(A, "report.pdf"))
    assert "bob only" in " ".join(qdrant_docs.texts(B, "report.pdf"))
    assert get_store().get(raw_pdf_key(B, "report.pdf")).data.endswith(b"bob only")


def test_the_case_conflict_still_applies_within_one_user(ingest):
    ingest(ALICE, "Report.pdf", "one")

    with pytest.raises(document_service.CaseInsensitiveNameConflictError):
        ingest(ALICE, "report.pdf", "two")

    ingest(BOB, "report.pdf", "bob")                           # another user: fine


def test_uploads_of_one_name_by_different_users_do_not_block_each_other():
    with document_service._reserve_for_processing(A, "report.pdf"):
        with document_service._reserve_for_processing(B, "report.pdf"):
            pass

        with pytest.raises(document_service.DocumentBeingProcessedError):
            with document_service._reserve_for_processing(A, "REPORT.pdf"):
                pass


# ==========================================================
# routes
# ==========================================================

@pytest.fixture
def api(monkeypatch):
    calls = []
    monkeypatch.setattr(upload_routes, "delete_document_vectors", lambda name, owner_key: calls.append((name, owner_key)))
    monkeypatch.setattr(upload_routes, "clear_all_cache", lambda: None)

    class Api:
        deleted = calls

        def as_user(self, user):
            main.app.dependency_overrides[get_current_user_id] = lambda: user
            return TestClient(main.app)

    yield Api()

    main.app.dependency_overrides.clear()


def store_pdf(user, body):
    get_store().put(raw_pdf_key(owner_key(user), "report.pdf"), body)
    document_registry.register_document(user, "report.pdf", pages=1, chunks=1)


def test_each_user_previews_their_own_file_under_a_shared_name(api):
    store_pdf(ALICE, b"%PDF alice")
    store_pdf(BOB, b"%PDF bob")

    assert api.as_user(ALICE).get("/documents/report.pdf/file").content == b"%PDF alice"
    assert api.as_user(BOB).get("/documents/report.pdf/file").content == b"%PDF bob"


def test_a_user_cannot_preview_select_or_delete_a_document_they_do_not_have(api):
    store_pdf(ALICE, b"%PDF alice")

    carol = api.as_user("carol")

    assert carol.get("/documents/report.pdf/file").status_code == 404
    assert carol.post("/documents/active/report.pdf").status_code == 404
    assert carol.delete("/documents/report.pdf").status_code == 404
    assert carol.get("/documents").json()["documents"] == []

    assert api.deleted == []
    assert get_store().get(raw_pdf_key(A, "report.pdf")) is not None


def test_deleting_my_document_removes_only_my_files_and_vectors(api):
    store_pdf(ALICE, b"%PDF alice")
    store_pdf(BOB, b"%PDF bob")

    assert api.as_user(ALICE).delete("/documents/report.pdf").status_code == 200

    assert api.deleted == [("report.pdf", A)]
    assert get_store().get(raw_pdf_key(A, "report.pdf")) is None
    assert get_store().get(raw_pdf_key(B, "report.pdf")) is not None
    assert document_registry.is_document_indexed(BOB, "report.pdf")


# ==========================================================
# retrieval and the answer cache
# ==========================================================

def test_retrieval_requires_an_owner_and_hands_it_to_every_search(monkeypatch):
    with pytest.raises(TypeError):
        query_runner.run_retrieval("question", "report.pdf")

    seen = {}
    monkeypatch.setattr(query_runner, "run_retrieval_pipeline", lambda q, force_hyde=False: {
        "query_type": "FACTUAL", "subqueries": ["q"], "hyde": None,
        "metadata": {"document_name": None, "page": None},
        "config": {"dense_top_k": 5, "bm25_top_k": 5, "passages": 3},
    })
    monkeypatch.setattr(query_runner, "retrieve_chunks", lambda queries, metadata, config, owner_key: seen.setdefault("dense", owner_key) and [])
    monkeypatch.setattr(query_runner, "bm25_search", lambda query, document_name, top_k, owner_key: seen.setdefault("bm25", owner_key) and [])
    monkeypatch.setattr(query_runner, "rerank_chunks", lambda q, chunks: chunks)

    query_runner.run_retrieval("question", "report.pdf", owner_key=A)

    assert seen == {"dense": A, "bm25": A}


def test_the_answer_cache_key_includes_the_user(monkeypatch):
    keys = []

    def lookup(key):
        keys.append(key)
        raise RuntimeError("stop after the cache lookup")

    monkeypatch.setattr(query_service, "get_cache", lookup)

    for user in (ALICE, BOB, ALICE):
        with pytest.raises(RuntimeError):
            query_service.process_query("What is in the report?", "report.pdf", user_id=user)

    assert keys[0] != keys[1]            # same document name, same question, different user
    assert keys[0] == keys[2]            # the same user still hits their own cache
    assert A in keys[0] and B in keys[1]


def test_process_query_and_stream_query_require_a_user():
    from app.services import query_stream

    with pytest.raises(TypeError):
        query_service.process_query("q", "report.pdf")

    with pytest.raises(TypeError):
        list(query_stream.stream_query("q", "report.pdf"))
