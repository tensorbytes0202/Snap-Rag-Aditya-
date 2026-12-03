"""Memory-only answering and dense/BM25 fallback regression coverage."""

import pytest

from app.core.config import settings
from app.core.identity import owner_key
from app.services import answering, query_context, query_runner, query_service, query_stream
from app.services.abrag import Attempt
from app.services.query_runner import Retrieval


OWNER = "alice"


def make_retrieval(chunks=(), *, query_type="CONVERSATION"):
    chunks = list(chunks)
    found = Retrieval(
        ["deadline"],
        query_type,
        {"dense_top_k": 5, "bm25_top_k": 5, "passages": 3, "batches": 0},
        results=list(chunks),
        ranked_chunks=list(chunks),
        limit=max(1, len(chunks)),
    )
    found.sources = [
        {
            "document": chunk.get("document", "notes.pdf"),
            "page": chunk["page"],
            "chunk_id": chunk.get("chunk_id", f"chunk-{index}"),
            "parent_id": chunk.get("parent_id", f"parent-{index}"),
            "text": chunk["text"],
            "parent_text": chunk.get("parent_text", ""),
        }
        for index, chunk in enumerate(chunks)
    ]
    return found


def memory_with_sentence():
    return {
        "turn": 4,
        "lambda": 1.0,
        "snapshots": [{"seq": 2, "similarity": 0.91}],
        "sentences": [],
        "tokens": 0,
        "state_items": 0,
        "state_text": "",
        "handoff_text": "",
        "candidates": [{"text": "The deadline is 15 November.", "source": "archive"}],
    }


def prepare_batch(monkeypatch, found, memory, contexts):
    monkeypatch.setattr(query_service, "get_cache", lambda _key: None)
    monkeypatch.setattr(query_service, "set_cache", lambda *_args: None)
    monkeypatch.setattr(settings, "FOLLOWUPS_ENABLED", False)
    monkeypatch.setattr(query_service, "retrieve_context", lambda *_args, **_kwargs: (found, memory))

    def make_attempt(question, retrieved, recalled, history, strategy):
        contexts.append(answering.full_context(retrieved, recalled))
        return Attempt(
            strategy,
            "The deadline is 15 November.",
            {"supported": True, "complete": True, "confidence": 0.95, "unsupported_claims": []},
            0.95,
            retrieved,
            {"model": 0.95},
        )

    monkeypatch.setattr(query_service, "make_attempt", make_attempt)


def test_batch_answers_from_verified_memory_when_document_retrieval_is_empty(monkeypatch):
    found = make_retrieval()
    memory = memory_with_sentence()
    contexts = []
    prepare_batch(monkeypatch, found, memory, contexts)

    response = query_service.process_query(
        "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
    )

    assert "The deadline is 15 November." in contexts[0]
    assert response["answer"] == "The deadline is 15 November."
    assert response["citations"] == []
    assert response["retrieved_memory"]["snapshots"] == [{"seq": 2, "similarity": 0.91}]
    assert response["retrieved_memory"]["sentences"][0]["source"] == "archive"


def test_batch_does_not_generate_when_documents_and_memory_are_empty(monkeypatch):
    found = make_retrieval()
    contexts = []
    prepare_batch(monkeypatch, found, None, contexts)

    response = query_service.process_query(
        "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
    )

    assert contexts == []
    assert response["verification"] == "FAILED"
    assert "No relevant information" in response["answer"]


def test_batch_fuses_document_evidence_and_memory(monkeypatch):
    chunk = {
        "document": "notes.pdf",
        "page": 8,
        "chunk_id": "c8",
        "parent_id": "p8",
        "text": "The document discusses deadlines.",
        "parent_text": "The document discusses deadlines.",
    }
    found = make_retrieval([chunk], query_type="EXPLANATION")
    memory = memory_with_sentence()
    contexts = []
    prepare_batch(monkeypatch, found, memory, contexts)

    response = query_service.process_query(
        "What is my deadline?", "notes.pdf", session=(OWNER, "chat"), user_id=OWNER
    )

    assert "The document discusses deadlines." in contexts[0]
    assert "The deadline is 15 November." in contexts[0]
    assert response["citations"][0]["page"] == 8
    assert response["retrieved_memory"]["sentences"][0]["source"] == "archive"


@pytest.mark.parametrize(
    ("memory", "status"),
    [
        (
            {
                "lambda": 1.0,
                "snapshots": [{"seq": 3, "similarity": 0.8}],
                "sentences": [],
                "tokens": 0,
                "state_items": 0,
                "state_text": "",
                "handoff_text": "",
                "candidates": [],
                "error": "reconstruction_failed",
            },
            "reconstruction_failed",
        ),
        (
            {
                "lambda": 1.0,
                "snapshots": [],
                "sentences": [],
                "tokens": 0,
                "state_items": 0,
                "state_text": "",
                "handoff_text": "",
                "candidates": [],
            },
            "empty",
        ),
    ],
)
def test_batch_surfaces_empty_or_failed_memory_without_generating(
    monkeypatch, memory, status
):
    found = make_retrieval()
    contexts = []
    prepare_batch(monkeypatch, found, memory, contexts)

    response = query_service.process_query(
        "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
    )

    assert contexts == []
    assert response["memory_status"] == status
    assert response["retrieved_memory"]["snapshots"] == memory["snapshots"]


def test_stream_and_batch_use_the_same_memory_context(monkeypatch):
    found = make_retrieval()
    batch_memory = memory_with_sentence()
    batch_contexts = []
    prepare_batch(monkeypatch, found, batch_memory, batch_contexts)
    query_service.process_query(
        "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
    )

    stream_contexts = []
    stream_memory = memory_with_sentence()

    def retrieve_context(_question, _document, _session, _user, **callbacks):
        callbacks["on_retrieval_complete"](found)
        return found, stream_memory

    monkeypatch.setattr(query_stream, "retrieve_context", retrieve_context)
    monkeypatch.setattr(
        query_stream,
        "stream_answer",
        lambda _question, context, *_args: stream_contexts.append(context)
        or iter(["The deadline is 15 November."]),
    )
    monkeypatch.setattr(
        query_stream,
        "check_answer",
        lambda question, answer, retrieved, memory, strategy: Attempt(
            strategy,
            answer,
            {"supported": True, "complete": True, "confidence": 0.95},
            0.95,
            retrieved,
            {"model": 0.95},
        ),
    )

    events = list(
        query_stream.stream_query(
            "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
        )
    )

    assert stream_contexts == batch_contexts
    assert {"type": "citations", "citations": [], "sources": []} in events
    memory_event = next(event for event in events if event.get("message") == "Memory recalled")
    assert memory_event["detail"]["snapshots"] == 1
    assert memory_event["detail"]["snapshot_refs"] == [
        {"seq": 2, "similarity": 0.91}
    ]
    assert memory_event["detail"]["sentence_sources"] == ["archive"]
    assert any(event["type"] == "verification" for event in events)


def test_stream_does_not_answer_when_memory_reconstruction_failed(monkeypatch):
    found = make_retrieval()
    memory = {
        "lambda": 1.0,
        "snapshots": [{"seq": 3, "similarity": 0.8}],
        "sentences": [],
        "tokens": 0,
        "state_items": 0,
        "state_text": "",
        "handoff_text": "",
        "candidates": [],
        "error": "reconstruction_failed",
    }
    monkeypatch.setattr(
        query_stream,
        "retrieve_context",
        lambda *_args, **_kwargs: (found, memory),
    )
    monkeypatch.setattr(
        query_stream,
        "stream_answer",
        lambda *_args: pytest.fail("must not generate without verified context"),
    )

    events = list(
        query_stream.stream_query(
            "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
        )
    )

    assert events[-1] == {
        "type": "error",
        "message": "No relevant information found in the selected document or conversation memory.",
        "memory_status": "reconstruction_failed",
    }


def test_stream_does_not_answer_when_memory_is_empty(monkeypatch):
    found = make_retrieval()
    empty_memory = {
        "lambda": 1.0,
        "snapshots": [],
        "sentences": [],
        "tokens": 0,
        "state_items": 0,
        "state_text": "",
        "handoff_text": "",
        "candidates": [],
    }
    monkeypatch.setattr(
        query_stream,
        "retrieve_context",
        lambda *_args, **_kwargs: (found, empty_memory),
    )
    monkeypatch.setattr(
        query_stream,
        "stream_answer",
        lambda *_args: pytest.fail("must not generate without verified context"),
    )

    events = list(
        query_stream.stream_query(
            "What is my deadline?", session=(OWNER, "chat"), user_id=OWNER
        )
    )

    assert events[-1]["type"] == "error"
    assert events[-1]["memory_status"] == "empty"


def test_retrieval_context_passes_authenticated_owner_to_retrieval(monkeypatch):
    seen = {}
    def retrieve(_question, _document, _step=None, *, owner_key):
        seen["owner"] = owner_key
        return make_retrieval()

    monkeypatch.setattr(query_context, "run_retrieval", retrieve)
    monkeypatch.setattr(query_context, "recall_memory", lambda *_args: None)

    query_context.retrieve_context("question", None, None, OWNER)

    assert seen == {"owner": owner_key(OWNER)}


def test_dense_and_bm25_queries_receive_the_same_owner_filter(monkeypatch):
    seen = {}

    def dense_search(_queries, _metadata, _config, *, owner_key, trace=None):
        seen["dense"] = owner_key
        return []

    def bm25_search(*, owner_key, **_kwargs):
        seen["bm25"] = owner_key
        return []

    monkeypatch.setattr(query_runner, "retrieve_chunks", dense_search)
    monkeypatch.setattr(query_runner, "bm25_search", bm25_search)
    monkeypatch.setattr(query_runner, "rerank_chunks", lambda _q, chunks: chunks)

    query_runner.run_retrieval(
        "question", "d.pdf", owner_key=owner_key(OWNER), plan=make_plan()
    )

    assert seen == {"dense": owner_key(OWNER), "bm25": owner_key(OWNER)}


def make_plan():
    return {
        "query_type": "FACTUAL",
        "subqueries": ["deadline"],
        "hyde": None,
        "metadata": {"document_name": None, "page": None},
        "config": {"dense_top_k": 5, "bm25_top_k": 5, "passages": 5, "batches": 0},
    }


@pytest.mark.parametrize(
    ("dense_hits", "bm25_hits", "expected"),
    [
        ([{"text": "dense", "document": "d.pdf", "page": 1, "parent_id": "p1"}],
         [{"text": "bm25", "document": "d.pdf", "page": 2, "parent_id": "p2"}], 2),
        ([{"text": "dense", "document": "d.pdf", "page": 1, "parent_id": "p1"}], [], 1),
        ([], [{"text": "bm25", "document": "d.pdf", "page": 2, "parent_id": "p2"}], 1),
        ([], [], 0),
    ],
)
def test_retrieval_fuses_or_falls_back_to_whichever_index_has_hits(
    monkeypatch, dense_hits, bm25_hits, expected
):
    monkeypatch.setattr(query_runner, "retrieve_chunks", lambda *_a, **_k: dense_hits)
    monkeypatch.setattr(query_runner, "bm25_search", lambda *_a, **_k: [(c, 1.0) for c in bm25_hits])
    reranked_inputs = []
    monkeypatch.setattr(
        query_runner,
        "rerank_chunks",
        lambda _question, chunks: reranked_inputs.append(list(chunks)) or list(chunks),
    )

    found = query_runner.run_retrieval(
        "question", "d.pdf", owner_key=owner_key(OWNER), plan=make_plan()
    )

    assert len(found.ranked_chunks) == expected
    assert len(reranked_inputs[0]) == expected
    if expected:
        assert found.sources
        assert "dense" in found.top_context or "bm25" in found.top_context
    else:
        assert found.sources == []
        assert found.top_context == ""


def test_rrf_boosts_shared_candidates_and_preserves_metadata():
    dense = [{"text": "shared", "document": "d.pdf", "page": 2, "chunk_id": "c2", "vector_score": 0.9}]
    bm25 = [
        {"text": "shared", "document": "d.pdf", "page": 2, "chunk_id": "c2", "bm25_score": 7.0},
        {"text": "keyword-only", "document": "d.pdf", "page": 3, "chunk_id": "c3", "bm25_score": 6.0},
    ]
    fused = query_runner.rrf_fusion(dense, bm25)

    assert [chunk["text"] for chunk in fused] == ["shared", "keyword-only"]
    assert fused[0]["document"] == "d.pdf" and fused[0]["page"] == 2
    assert fused[0]["vector_score"] == 0.9 and fused[0]["bm25_score"] == 7.0
    assert fused[0]["retrieval_sources"] == ["dense", "bm25"]
    assert fused[0]["rrf_score"] > fused[1]["rrf_score"]


def test_rrf_keeps_same_text_candidates_from_both_indexes_when_chunk_identity_differs():
    dense = [
        {"text": "same text", "document": "d.pdf", "page": 1, "chunk_id": "dense-1", "parent_id": "p1"},
        {"text": "same text", "document": "d.pdf", "page": 2, "chunk_id": "dense-2", "parent_id": "p2"},
    ]
    bm25 = [
        {"text": "same text", "document": "d.pdf", "page": 3, "chunk_id": "bm25-3", "parent_id": "p3"},
    ]

    fused = query_runner.rrf_fusion(dense, bm25)

    assert {(chunk["chunk_id"], chunk["page"]) for chunk in fused} == {
        ("dense-1", 1),
        ("dense-2", 2),
        ("bm25-3", 3),
    }


def test_reranker_fails_explicitly_when_score_count_does_not_match_candidates(monkeypatch):
    from app.services import reranker_services

    monkeypatch.setattr(
        reranker_services,
        "get_cross_encoder",
        lambda: type("Encoder", (), {"predict": lambda self, pairs: [0.5]})(),
    )

    with pytest.raises(RuntimeError, match="1 score\\(s\\) for 2 candidate\\(s\\)"):
        reranker_services.rerank_chunks(
            "question",
            [{"text": "first"}, {"text": "second"}],
        )


def test_retrieval_trace_records_stage_candidates_and_context_exclusions(monkeypatch):
    plan = make_plan()
    plan["hyde"] = "hypothetical answer"
    plan["config"]["passages"] = 1
    dense_hits = [
        {
            "text": "dense evidence one",
            "document": "d.pdf",
            "page": 1,
            "chunk_id": "dense-1",
            "parent_id": "p1",
            "vector_score": 0.91,
        },
        {
            "text": "dense evidence two",
            "document": "d.pdf",
            "page": 2,
            "chunk_id": "dense-2",
            "parent_id": "p2",
            "vector_score": 0.82,
        },
    ]
    bm25_hit = {
        "text": "keyword evidence",
        "document": "d.pdf",
        "page": 3,
        "chunk_id": "bm25-3",
        "parent_id": "p3",
    }
    expected_owner = owner_key(OWNER)

    def dense_search(queries, _metadata, _config, *, owner_key, trace=None):
        assert owner_key == expected_owner
        if trace is not None:
            trace.extend(
                {"query": query, "candidates": [{"page": hit["page"]} for hit in dense_hits]}
                for query in queries
            )
        return list(dense_hits)

    monkeypatch.setattr(query_runner, "retrieve_chunks", dense_search)
    monkeypatch.setattr(query_runner, "bm25_search", lambda *_a, **_k: [(bm25_hit, 6.0)])
    monkeypatch.setattr(query_runner, "rerank_chunks", lambda _question, chunks: list(chunks))

    found = query_runner.run_retrieval(
        "question",
        "d.pdf",
        owner_key=owner_key(OWNER),
        plan=plan,
        capture_trace=True,
    )
    trace = found.trace_snapshot()
    stage = trace["query_stages"][0]

    assert trace["plan"]["query_type"] == "FACTUAL"
    assert trace["plan"]["hyde_query"] == "hypothetical answer"
    assert [row["query"] for row in stage["dense_searches"]] == [
        "deadline",
        "hypothetical answer",
    ]
    assert [row["page"] for row in stage["dense_candidates"]] == [1, 2]
    assert [row["page"] for row in stage["bm25_candidates"]] == [3]
    assert {row["page"] for row in stage["rrf_candidates"]} == {1, 2, 3}
    assert {row["page"] for row in stage["reranker_input"]} == {1, 2, 3}
    assert {row["page"] for row in stage["reranked_output"]} == {1, 2, 3}
    assert trace["context_selection"]["final_pages"] == [1]
    assert {
        (row["page"], row["reason"])
        for row in trace["context_selection"]["excluded"]
    } == {(2, "context_passage_limit"), (3, "context_passage_limit")}


def test_duplicate_parent_passages_are_deduplicated_after_reranking(monkeypatch):
    plan = make_plan()
    plan["subqueries"] = ["first", "second"]
    chunk = {"text": "same text", "document": "d.pdf", "page": 4, "parent_id": "p4", "chunk_id": "c4"}
    monkeypatch.setattr(query_runner, "retrieve_chunks", lambda *_a, **_k: [chunk])
    monkeypatch.setattr(query_runner, "bm25_search", lambda *_a, **_k: [])
    monkeypatch.setattr(query_runner, "rerank_chunks", lambda _q, chunks: list(chunks))

    found = query_runner.run_retrieval("question", "d.pdf", owner_key=owner_key(OWNER), plan=plan)

    assert len(found.ranked_chunks) == 1
    assert found.ranked_chunks[0]["parent_id"] == "p4"


@pytest.mark.parametrize("failing_source", ["dense", "bm25"])
def test_retrieval_errors_are_not_silently_converted_to_empty_results(monkeypatch, failing_source):
    error = RuntimeError(f"{failing_source} backend unavailable")
    monkeypatch.setattr(query_runner, "retrieve_chunks", lambda *_a, **_k: (_ for _ in ()).throw(error)
                        if failing_source == "dense" else [])
    monkeypatch.setattr(query_runner, "bm25_search", lambda *_a, **_k: (_ for _ in ()).throw(error)
                        if failing_source == "bm25" else [])
    monkeypatch.setattr(query_runner, "rerank_chunks", lambda _q, chunks: chunks)

    with pytest.raises(RuntimeError, match="backend unavailable"):
        query_runner.run_retrieval("question", "d.pdf", owner_key=owner_key(OWNER), plan=make_plan())
