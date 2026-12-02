"""Endpoints added for the Next.js web app: deleting chats and documents,
previewing a stored PDF, and the passage previews sent with citations."""

import os

import pytest
from fastapi.testclient import TestClient

from app.api.routes import upload as upload_routes
from app.core.config import settings
from app.core.identity import owner_key
from app.core.security import get_current_user_id
from app.services import document_registry, session_store, snapshot_store
from app.services.document_paths import bm25_index_key, raw_pdf_key
from app.storage import get_chat_store, get_store
from app.services.retrieval_pipeline import source_previews

import main


@pytest.fixture
def as_user():
    """as_user("alice") makes the test client act as that user."""

    def switch(user_id):
        main.app.dependency_overrides[get_current_user_id] = lambda: user_id

    switch("alice")

    yield switch

    main.app.dependency_overrides.clear()


@pytest.fixture
def client(as_user):
    return TestClient(main.app)


# ---------- DELETE /chats/{id} ----------

def test_deleting_a_chat_removes_its_turns_and_memory(client, qdrant):
    chat_id = client.post("/chats").json()["chat_id"]
    session_store.append_turn("alice", chat_id, "q", "a")
    snapshot_store.append_cqm("alice", chat_id, {"turn": 1, "cis": 0.9, "headroom": 0.8})

    memory_prefix = f"memory/{owner_key('alice')}/{chat_id}/"
    assert get_chat_store().list(memory_prefix)

    assert client.delete(f"/chats/{chat_id}").json() == {"deleted": chat_id}

    assert client.get(f"/chats/{chat_id}/messages").status_code == 404
    assert get_chat_store().list(memory_prefix) == []
    assert all(c["chat_id"] != chat_id for c in client.get("/chats").json()["chats"])


def test_another_user_cannot_delete_a_chat(client, as_user):
    chat_id = client.post("/chats").json()["chat_id"]

    as_user("mallory")
    assert client.delete(f"/chats/{chat_id}").status_code == 404

    as_user("alice")
    assert client.get(f"/chats/{chat_id}/messages").status_code == 200


def test_deleting_a_missing_or_malformed_chat_is_404(client):
    assert client.delete("/chats/" + "0" * 32).status_code == 404
    assert client.delete("/chats/not-a-chat-id").status_code == 404


# ---------- documents ----------

@pytest.fixture
def stored_document(tmp_storage, monkeypatch):
    """alice's registered d.pdf with a raw file and a BM25 index on disk."""

    raw = raw_pdf_key(owner_key("alice"), "d.pdf")
    index = bm25_index_key(owner_key("alice"), "d.pdf")
    get_store().put(raw, b"%PDF-1.4 test")
    get_store().put(index, b"index")

    document_registry.register_document("alice", "d.pdf", pages=1, chunks=1)

    calls = {"vectors": [], "cache": 0}
    monkeypatch.setattr(
        upload_routes, "delete_document_vectors",
        lambda name, owner_key: calls["vectors"].append((name, owner_key)),
    )
    monkeypatch.setattr(upload_routes, "clear_all_cache", lambda: calls.__setitem__("cache", calls["cache"] + 1))

    return {"raw": raw, "index": index, "calls": calls}


def test_the_owner_can_preview_the_stored_pdf(client, stored_document):
    response = client.get("/documents/d.pdf/file")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF")


def test_another_user_cannot_preview_or_delete_a_document(client, as_user, stored_document):
    as_user("mallory")

    assert client.get("/documents/d.pdf/file").status_code == 404
    assert client.delete("/documents/d.pdf").status_code == 404

    assert get_store().get(stored_document["raw"]) is not None
    assert stored_document["calls"]["vectors"] == []
    assert document_registry.is_document_indexed("alice", "d.pdf")


@pytest.mark.parametrize("name", ["notes.txt", "a%5Cb.pdf", "x%2F..%2Fy.pdf", "missing.pdf"])
def test_names_that_are_not_stored_pdfs_are_404(client, stored_document, name):
    assert client.delete(f"/documents/{name}").status_code == 404
    assert client.get(f"/documents/{name}/file").status_code == 404


def test_deleting_a_document_removes_vectors_index_file_and_registry_entry(client, stored_document):
    document_registry.set_active_document("alice", "d.pdf")

    assert client.delete("/documents/d.pdf").json() == {"deleted": "d.pdf"}

    assert stored_document["calls"]["vectors"] == [("d.pdf", owner_key("alice"))]
    assert stored_document["calls"]["cache"] == 1
    assert get_store().get(stored_document["raw"]) is None
    assert get_store().get(stored_document["index"]) is None
    assert not document_registry.is_document_indexed("alice", "d.pdf")
    assert document_registry.get_active_document("alice") is None
    assert client.get("/documents").json()["documents"] == []


def test_a_deleted_document_can_be_uploaded_again(client, as_user, stored_document):
    client.delete("/documents/d.pdf")

    assert not document_registry.is_document_indexed("alice", "d.pdf")
    assert document_registry.find_conflicting_name("alice", "d.pdf") is None


# ---------- passage previews on the stream ----------

def test_source_previews_carry_text_and_scores_and_are_trimmed():
    sources = [
        {"document": "d.pdf", "page": i, "text": "x" * 2000, "parent_text": "parent", "chunk_id": "c", "vector_score": 0.5, "bm25_score": None, "rerank_score": 3.2, "retrieval_type": "dense"}
        for i in range(8)
    ]

    previews = source_previews(sources)

    assert len(previews) == 5
    assert previews[0] == {
        "document": "d.pdf",
        "page": 0,
        "text": "x" * 700,
        "vector_score": 0.5,
        "bm25_score": None,
        "rerank_score": 3.2,
        "retrieval_type": "dense",
    }
    assert "parent_text" not in previews[0]
