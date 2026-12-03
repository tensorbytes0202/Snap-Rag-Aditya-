"""Citation, configuration-fingerprint and resumable benchmark regressions."""

import json

import pytest

from benchmarks.docqa import scoring


ITEM = {
    "id": "q1",
    "question": "What is Rule Alpha?",
    "answerable": True,
    "pages": [10, 11],
    "facts": [
        {"a": r"Rule Alpha", "e": r"Rule Alpha"},
        {"a": r"section Beta", "e": r"section Beta"},
    ],
}


def test_citation_metrics_use_answer_references_and_map_them_to_retrieved_sources():
    sources = [
        {
            "document": "book.pdf",
            "page": 10,
            "chunk_id": "c10",
            "parent_id": "p10",
            "text": "Rule Alpha is stated here.",
        },
        {
            "document": "book.pdf",
            "page": 12,
            "chunk_id": "c12",
            "parent_id": "p12",
            "text": "An unrelated passage.",
        },
    ]
    citation_refs = [
        {"source_id": 1, "document": "book.pdf", "page": 10},
        {"source_id": 2, "document": "book.pdf", "page": 12},
    ]

    metrics = scoring.score_citations(
        ITEM, "Rule Alpha applies (PDF p. 10). Another claim (PDF p. 99).", sources, citation_refs
    )

    assert metrics["citation_precision"] == 0.5
    assert metrics["citation_recall"] == 0.5
    assert metrics["citation_page_accuracy"] == 0.5
    assert metrics["citation_coverage"] is True
    assert metrics["invalid_citation_rate"] == 0.5
    assert metrics["unsupported_citation_rate"] == 0.0
    assert metrics["answer_citations"][0]["source_ids"] == [1]
    assert metrics["answer_citations"][0]["provenance"] == "retrieved_source"
    assert metrics["answer_citations"][1]["provenance"] == "unmatched"


def test_citation_metrics_distinguish_unsupported_sources_from_invalid_references():
    sources = [
        {
            "document": "book.pdf",
            "page": 11,
            "chunk_id": "c11",
            "parent_id": "p11",
            "text": "This page does not contain either expected fact.",
        }
    ]
    citations = [{"source_id": 1, "document": "book.pdf", "page": 11}]

    metrics = scoring.score_citations(ITEM, "See (PDF p. 11).", sources, citations)

    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_recall"] == 0.5
    assert metrics["citation_page_accuracy"] == 1.0
    assert metrics["invalid_citation_rate"] == 0.0
    assert metrics["unsupported_citation_rate"] == 1.0
    assert metrics["answer_citations"][0]["provenance"] == "retrieved_source"
    assert metrics["answer_citations"][0]["supported_by_evidence"] is False


def test_source_markers_in_actual_answers_are_scored_against_document_and_page():
    sources = [
        {
            "document": "book.pdf",
            "page": 10,
            "text": "Rule Alpha applies.",
            "parent_text": "Rule Alpha applies.",
        },
        {
            "document": "book.pdf",
            "page": 11,
            "text": "Section Beta.",
            "parent_text": "Section Beta.",
        },
    ]
    citation_refs = [
        {"source_id": 1, "document": "book.pdf", "page": 10},
        {"source_id": 2, "document": "book.pdf", "page": 11},
    ]

    metrics = scoring.score_citations(
        ITEM,
        "Rule Alpha [Source: book.pdf, PDF page 10, 11].",
        sources,
        citation_refs,
    )

    assert [citation["page"] for citation in metrics["answer_citations"]] == [10, 11]
    assert [citation["source_ids"] for citation in metrics["answer_citations"]] == [[1], [2]]
    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_recall"] == 1.0
    assert metrics["citation_page_accuracy"] == 1.0


def test_parenthetical_with_multiple_pdf_page_citations_keeps_each_page():
    sources = [
        {"document": "book.pdf", "page": 10, "text": "Rule Alpha."},
        {"document": "book.pdf", "page": 12, "text": "Section Beta."},
    ]
    citation_refs = [
        {"source_id": 1, "document": "book.pdf", "page": 10},
        {"source_id": 2, "document": "book.pdf", "page": 12},
    ]

    metrics = scoring.score_citations(
        ITEM,
        "Rule Alpha applies (PDF p. 10, PDF p. 12).",
        sources,
        citation_refs,
    )

    assert [citation["page"] for citation in metrics["answer_citations"]] == [10, 12]
    assert metrics["citation_precision"] == 1.0
    assert metrics["citation_page_accuracy"] == 0.5


def test_unanswerable_correction_citations_are_checked_against_the_correction_evidence():
    item = {
        "answerable": False,
        "pages": [412],
        "facts": [],
        "correction": r"Chatterji|no\s+(pet\s+)?dog",
    }
    sources = [{
        "document": "book.pdf",
        "page": 25,
        "text": "Cuddles is associated with the Chatterji household.",
    }]
    citation_refs = [{"source_id": 1, "document": "book.pdf", "page": 25}]

    metrics = scoring.score_citations(
        item,
        "Cuddles is Chatterji's dog (PDF p. 25); no Rupa dog is named.",
        sources,
        citation_refs,
    )

    assert metrics["unsupported_citation_rate"] == 0.0
    assert metrics["answer_citations"][0]["supported_by_evidence"] is True


def test_citation_metrics_handle_absent_and_malformed_citations():
    none = scoring.score_citations(ITEM, "No citation.", [], [])
    malformed = scoring.score_citations(ITEM, "See (PDF p. nope).", [], [])

    assert none["citation_coverage"] is False
    assert none["citation_precision"] is None
    assert none["citation_recall"] == 0.0
    assert none["citation_page_accuracy"] is None
    assert none["invalid_citation_rate"] is None
    assert malformed["citation_coverage"] is False
    assert malformed["invalid_citation_rate"] == 1.0
    assert malformed["answer_citations"][0]["page"] is None


def test_unanswerable_questions_do_not_receive_gold_page_credit():
    item = {"id": "q2", "answerable": False, "pages": [], "facts": []}
    sources = [{"document": "book.pdf", "page": 1, "text": "Any source."}]
    citations = [{"source_id": 1, "document": "book.pdf", "page": 1}]

    metrics = scoring.score_citations(item, "See (PDF p. 1).", sources, citations)

    assert metrics["citation_precision"] is None
    assert metrics["citation_recall"] is None
    assert metrics["citation_page_accuracy"] is None
    assert metrics["citation_coverage"] is False
    assert metrics["unsupported_citation_rate"] == 1.0


def test_result_keys_include_answer_affecting_configuration_and_dataset_identity():
    from benchmarks.docqa import run

    item = {"id": "q1", "question": "What is Rule Alpha?"}
    config = {"provider": "gateway", "model": "model-a", "dataset_sha256": "abc"}

    key = run.result_cache_key("snaprag", item, config)

    assert key == run.result_cache_key("snaprag", item, dict(config))
    assert key != run.result_cache_key("snaprag", item, {**config, "model": "model-b"})
    assert key != run.result_cache_key("dense_k5", item, config)


def test_question_ids_select_exact_representative_questions():
    from benchmarks.docqa import run

    questions = [
        {"id": "q01", "type": "multi_hop"},
        {"id": "q02", "type": "detail"},
        {"id": "q66", "type": "false_premise"},
    ]

    selected = run.select_questions(questions, question_ids="q02,q01,q66")

    assert [item["id"] for item in selected] == ["q02", "q01", "q66"]


def test_question_selection_rejects_unknown_ids_and_conflicting_limits():
    from benchmarks.docqa import run

    questions = [{"id": "q01"}]

    with pytest.raises(ValueError, match="unknown question"):
        run.select_questions(questions, question_ids="q99")
    with pytest.raises(ValueError, match="cannot be combined"):
        run.select_questions(questions, limit=1, question_ids="q01")


def test_collection_preflight_is_read_only_and_checks_owner_scoped_indexes(monkeypatch):
    from types import SimpleNamespace

    from app.core.config import settings
    from app.services import bm25_index
    from app.repositories.vector_repository import DOCUMENT_INDEXES
    from benchmarks.docqa import run
    from benchmarks.owner import DOC_OWNER_KEY

    payload_schema = {
        key: SimpleNamespace(data_type=value.value)
        for key, value in DOCUMENT_INDEXES.items()
    }
    point = SimpleNamespace(
        id="point-1",
        payload={
            "owner_key": DOC_OWNER_KEY,
            "document_name": "book.pdf",
            "page": 1,
            "chunk_id": "chunk-1",
            "parent_id": "parent-1",
            "parent_text": "Rule Alpha.",
            "text": "Rule Alpha.",
        },
        vector=[0.0] * settings.EMBEDDING_DIM,
    )

    class ReadOnlyQdrant:
        def get_collection(self, collection_name):
            assert collection_name == settings.COLLECTION_NAME
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(
                        vectors=SimpleNamespace(
                            size=settings.EMBEDDING_DIM,
                            distance="Cosine",
                        )
                    )
                ),
                payload_schema=payload_schema,
            )

        def count(self, collection_name, count_filter, exact):
            assert collection_name == settings.COLLECTION_NAME
            assert exact is True
            return SimpleNamespace(count=1)

        def scroll(self, **kwargs):
            assert kwargs["limit"] == 256
            return [point], None

        def create_collection(self, **_kwargs):
            pytest.fail("benchmark preflight must not create collections")

        def create_payload_index(self, **_kwargs):
            pytest.fail("benchmark preflight must not write payload indexes")

    monkeypatch.setattr(
        "app.api.dependencies.qdrant.qdrant_client",
        ReadOnlyQdrant(),
    )
    monkeypatch.setattr(
        bm25_index,
        "load_index",
        lambda _owner, _document: {
            "bm25": SimpleNamespace(tokenizer_version=2),
            "chunks": [{
                "document": "book.pdf",
                "page": 1,
                "chunk_id": "chunk-1",
                "parent_id": "parent-1",
                "parent_text": "Rule Alpha.",
                "text": "Rule Alpha.",
            }],
        },
    )

    result = run.validate_existing_collection("book.pdf")

    assert result["owned_point_count"] == 1
    assert result["bm25_chunk_count"] == 1
    assert result["qdrant_content_sha256"]
    assert result["bm25_content_sha256"]

    monkeypatch.setattr(
        bm25_index,
        "load_index",
        lambda _owner, _document: {
            "bm25": SimpleNamespace(tokenizer_version=2),
            "chunks": [{
                "document": "another.pdf",
                "page": 1,
                "text": "Wrong document.",
            }],
        },
    )
    with pytest.raises(RuntimeError, match="mismatched document"):
        run.validate_existing_collection("book.pdf")


def test_experiment_metadata_excludes_secret_fields_and_records_requested_provenance(monkeypatch):
    from benchmarks.docqa import run

    monkeypatch.setattr(run, "_git_state", lambda: {
        "commit": "f" * 40,
        "dirty": True,
        "dirty_files": ["app/services/query_runner.py"],
        "worktree_fingerprint": "a" * 64,
    })
    data = {"document": "book.pdf", "questions": [{"id": "q1"}]}

    metadata = run.experiment_metadata(data, ["dense_k5"], seed=7, temperature=0)

    rendered = json.dumps(metadata).lower()
    assert metadata["git"]["commit"] == "f" * 40
    assert metadata["git"]["dirty"] is True
    assert metadata["dataset"]["sha256"]
    assert metadata["owner_scope_fingerprint"]
    assert metadata["retrieval_configuration"]
    assert metadata["model"] == metadata["provider_configuration"]["model"]
    assert metadata["seed"] == 7
    assert not any(word in rendered for word in ("api_key", "password", "secret", "token"))


def test_failed_rows_are_not_successful_resume_cache_entries():
    from benchmarks.docqa import run

    key = run.result_cache_key("snaprag", {"id": "q1"}, {"model": "m"})
    failed = {"arch": "snaprag", "id": "q1", "status": "failed", "result_key": key}
    success = {"arch": "snaprag", "id": "q1", "status": "success", "result_key": key}

    assert run.completed_result_keys([failed]) == set()
    assert run.completed_result_keys([success]) == {("snaprag", "q1", key)}


def test_resume_output_path_never_overwrites_its_source(tmp_path):
    from benchmarks.docqa import run

    source = tmp_path / "historical.json"
    source.write_text("{}", encoding="utf-8")

    destination = run.resume_output_path(str(source), None)

    assert destination != str(source)
    assert source.read_text(encoding="utf-8") == "{}"


def test_benchmark_output_paths_refuse_existing_results_or_reports(tmp_path):
    from benchmarks.docqa import run

    result = tmp_path / "run.json"
    report = tmp_path / "run.md"
    result.write_text("historical", encoding="utf-8")
    with pytest.raises(FileExistsError, match="run.json"):
        run.ensure_new_output_paths(str(result))

    result.unlink()
    report.write_text("historical report", encoding="utf-8")
    with pytest.raises(FileExistsError, match="run.md"):
        run.ensure_new_output_paths(str(result))


def test_resume_output_refuses_an_existing_explicit_destination(tmp_path):
    from benchmarks.docqa import run

    source = tmp_path / "source.json"
    destination = tmp_path / "existing.json"
    source.write_text("source", encoding="utf-8")
    destination.write_text("destination", encoding="utf-8")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        run.resume_output_path(str(source), str(destination))
    assert source.read_text(encoding="utf-8") == "source"
    assert destination.read_text(encoding="utf-8") == "destination"


def test_result_files_do_not_change_the_code_fingerprint_used_for_resume(monkeypatch):
    from benchmarks.docqa import run

    status_text = ["?? benchmarks/results/source.json\n"]

    def fake_run(command, **_kwargs):
        if command[1] == "rev-parse":
            return type("Result", (), {"stdout": "f" * 40})()
        if command[1] == "status":
            return type("Result", (), {"stdout": status_text[0]})()
        if command[1] == "diff":
            return type("Result", (), {"stdout": b"tracked application diff"})()
        if command[1] == "ls-files":
            return type("Result", (), {"stdout": ""})()
        raise AssertionError(f"unexpected git command: {command}")

    monkeypatch.setattr(run.subprocess, "run", fake_run)

    original = run._git_state()
    status_text[0] = "?? benchmarks/results/resumed-output.json\n"
    resumed = run._git_state()

    assert original["dirty"] is True
    assert original["worktree_fingerprint"] == resumed["worktree_fingerprint"]


def test_ask_preserves_answer_citations_sources_verification_and_trace(monkeypatch):
    from app.core import metrics
    from benchmarks.docqa import run
    expected_verification = {
        "supported": False,
        "complete": False,
        "unsupported_claims": ["An unsupported statement."],
        "missing_parts": ["the named locality"],
        "confidence": 0.4,
    }

    def verify(question, answer, context):
        assert question == ITEM["question"]
        assert answer == "Rule Alpha applies (PDF p. 10).\n\nVerification warning."
        assert "Rule Alpha is stated here." in context
        return expected_verification

    def answer(_question, _document, offline=False):
        metrics.record_llm_retry()
        return {
            "answer": "Rule Alpha applies (PDF p. 10).\n\nVerification warning.",
            "original_answer": "Rule Alpha applies (PDF p. 10).",
            "chunks": [{
                "document": "book.pdf",
                "page": 10,
                "chunk_id": "c10",
                "parent_id": "p10",
                "text": "Rule Alpha is stated here.",
                "vector_score": 0.8,
            }],
            "context": "[Source: book.pdf, PDF page 10] Rule Alpha is stated here.",
            "verification": {"supported": True, "unsupported_claims": []},
            "supported": True,
            "confidence": 0.9,
        }

    monkeypatch.setitem(
        run.architectures.ARCHITECTURES,
        "instrumentation_test",
        ("test", answer, {}, "test"),
    )
    monkeypatch.setattr(run, "verify_answer", verify)
    item = {
        **ITEM,
        "type": "detail",
        "difficulty": "easy",
        "facts": [{"a": "Rule Alpha", "e": "Rule Alpha"}],
        "pages": [10],
    }

    row = run.ask("instrumentation_test", item, "book.pdf", False, "result-key")

    assert row["status"] == "success", row.get("error", row)
    assert row["original_answer"] == "Rule Alpha applies (PDF p. 10)."
    assert row["answer"] != row["original_answer"]
    assert row["citation_ids"] == [1]
    assert row["cited_document_ids"] == ["book.pdf"]
    assert row["cited_page_numbers"] == [10]
    assert row["citation_provenance"] == ["retrieved_source"]
    assert row["retrieved_sources"][0]["chunk_id"] == "c10"
    assert row["verification_verdict"] is True
    assert row["evaluation_verification"] == expected_verification
    assert row["answer_faithful"] is False
    assert row["answer_complete"] is False
    assert row["unsupported_claims"] == ["An unsupported statement."]
    assert row["unsupported_claim_count"] == 1
    assert row["missing_parts"] == ["the named locality"]
    assert row["fact_score"] == 1.0
    assert row["retries"] == 1
    assert row["token_usage"] == {"prompt": 0, "completion": 0}


def test_snaprag_attempt_trace_preserves_completeness_and_pages(monkeypatch):
    from app.services.abrag import Attempt
    from app.services.query_runner import Retrieval
    from benchmarks.docqa import architectures

    chunk = {
        "document": "book.pdf",
        "page": 31,
        "chunk_id": "c31",
        "parent_id": "p31",
        "text": "passage",
        "rerank_score": 0.8,
    }
    found = Retrieval(
        ["question"],
        "FACTUAL",
        {},
        ranked_chunks=[chunk],
        limit=1,
        trace={
            "original_query": "question",
            "plan": {"query_type": "FACTUAL"},
            "query_stages": [{
                "query": "question",
                "dense_candidates": [{"page": 31, "scores": {"vector_score": 0.9}}],
                "bm25_candidates": [],
                "rrf_candidates": [{"page": 31}],
                "reranker_input": [{"page": 31}],
                "reranked_output": [{"page": 31}],
            }],
            "merged_candidates": [{"page": 31}],
            "merge_exclusions": [],
        },
    )
    verification = {
        "supported": True,
        "complete": False,
        "missing_parts": ["the locality"],
        "unsupported_claims": [],
    }
    attempt = Attempt(
        "initial",
        "answer",
        verification,
        0.79,
        found,
        {"model": 0.99, "similarity": 0.9, "spread": 0.8},
    )
    monkeypatch.setattr(architectures, "run_retrieval", lambda *_args, **_kwargs: found)
    monkeypatch.setattr(architectures, "make_attempt", lambda *_args, **_kwargs: attempt)
    monkeypatch.setattr(
        architectures,
        "run_batches",
        lambda _question, _first, _retrieve, _attempt_from: (attempt, [attempt.summary()]),
    )
    monkeypatch.setattr(architectures, "present_answer", lambda current: current.answer)

    result = architectures._adaptive("question", "book.pdf")

    assert result["attempts"] == [{
        **attempt.summary(),
        "answer": "answer",
        "retrieval_trace": found.trace_snapshot(),
    }]
    assert result["attempts"][0]["complete"] is False
    assert result["attempts"][0]["missing_parts"] == ["the locality"]
    assert result["attempts"][0]["pages"] == [31]
    retrieval_trace = result["attempts"][0]["retrieval_trace"]
    assert retrieval_trace["original_query"] == "question"
    assert retrieval_trace["query_stages"][0]["dense_candidates"][0]["scores"]["vector_score"] == 0.9
    assert retrieval_trace["context_selection"]["final_pages"] == [31]


def test_evaluation_verification_failure_keeps_answer_trace_and_fails_question(monkeypatch):
    from benchmarks.docqa import run

    def answer(_question, _document, offline=False):
        return {
            "answer": "Rule Alpha applies.",
            "chunks": [{
                "document": "book.pdf",
                "page": 10,
                "chunk_id": "c10",
                "parent_id": "p10",
                "text": "Rule Alpha is stated here.",
            }],
            "context": "[Source: book.pdf, PDF page 10] Rule Alpha is stated here.",
        }

    monkeypatch.setitem(
        run.architectures.ARCHITECTURES,
        "verification_failure_test",
        ("test", answer, {}, "test"),
    )

    def fail_verification(*_args):
        raise RuntimeError("evaluation verifier unavailable")

    monkeypatch.setattr(run, "verify_answer", fail_verification)
    item = {**ITEM, "type": "detail", "difficulty": "easy"}

    row = run.ask("verification_failure_test", item, "book.pdf", False, "result-key")

    assert row["status"] == "failed"
    assert row["error_stage"] == "evaluation_verification"
    assert row["answer"] == "Rule Alpha applies."
    assert row["retrieved_sources"][0]["page"] == 10
    assert row["answer_faithful"] is None
    assert row["answer_complete"] is None


def test_rate_limited_questions_are_not_marked_successful(monkeypatch):
    from benchmarks.docqa import run

    def rate_limited(*_args, **_kwargs):
        raise RuntimeError("Error code: 429 quota exhausted")

    monkeypatch.setitem(
        run.architectures.ARCHITECTURES,
        "rate_limit_test",
        ("test", rate_limited, {}, "test"),
    )
    item = {**ITEM, "type": "detail", "difficulty": "easy"}

    row = run.ask("rate_limit_test", item, "book.pdf", False, "result-key")

    assert row["status"] == "rate_limited", row.get("error", row)
    assert "error" in row
    assert run.completed_result_keys([row]) == set()


def test_status_counts_keep_pending_and_failures_distinct():
    from benchmarks.docqa import run

    result = {
        "meta": {},
        "rows": [
            {"arch": "snaprag", "id": "q1", "result_key": "k1", "status": "failed", "attempt": 1},
            {"arch": "snaprag", "id": "q2", "result_key": "k2", "status": "pending", "attempt": 1},
            {"arch": "snaprag", "id": "q3", "result_key": "k3", "status": "rate_limited", "attempt": 1},
        ],
    }

    run._refresh_status_counts(result)

    assert result["meta"]["question_status_counts"] == {
        "failed": 1,
        "pending": 1,
        "rate_limited": 1,
    }
    assert result["meta"]["pending_questions"] == [{"arch": "snaprag", "id": "q2"}]
