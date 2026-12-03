"""Runs the document-QA architecture comparison and writes a results file and a report.

    python -m benchmarks.docqa.run                         # every architecture, every question
    python -m benchmarks.docqa.run --archs dense_k5,snaprag --limit 10
    python -m benchmarks.docqa.run --retrieval-only        # no LLM: retrieval metrics only
    python -m benchmarks.docqa.run --resume benchmarks/results/docqa_<time>.json

Needs Qdrant with the document indexed (upload it once). Results are saved after
every answer, so an interrupted run continues with --resume. Resuming writes a
new sibling file unless --out is provided; the source results are never
overwritten. Existing points must carry the benchmark owner's owner_key;
unowned legacy points are not assigned to a user automatically.
"""

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from dotenv import load_dotenv

load_dotenv(os.path.join(ROOT, "..", ".env"))
load_dotenv(os.path.join(ROOT, ".env"))

from app.core.config import settings
from app.core.exceptions import LLMProviderError
from app.core.metrics import count_llm_calls
from app.services import llm_provider
from app.services.retrieval_pipeline import build_citations, build_sources
from app.services.verification_service import verify_answer
from benchmarks.atomic import dump_json
from benchmarks.docqa import architectures
from benchmarks.docqa.report import write_report
from benchmarks.docqa.scoring import score_answer, score_citations, score_retrieval
from benchmarks.owner import DOC_OWNER_KEY


def offline_llm() -> None:
    """Makes every LLM call fail, so only the retrieval (with SnapRAG's offline
    fallbacks for the planner and HyDE) is measured."""

    real = llm_provider.chat

    def refuse(*args, **kwargs):
        raise LLMProviderError("retrieval-only run")

    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("app.") and getattr(module, "chat", None) is real:
            module.chat = refuse


def _git_state() -> dict:
    """Return provenance without exposing file contents or environment secrets."""

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=True
    ).stdout.strip()
    status_result = subprocess.run(
        ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT, check=True
    )
    status = status_result.stdout.splitlines()
    code_paths = ["app", "benchmarks/docqa", "benchmarks/owner.py", "benchmarks/atomic.py"]
    diff = subprocess.run(
        ["git", "diff", "--binary", "HEAD", "--", *code_paths],
        capture_output=True,
        cwd=ROOT,
        check=True,
    ).stdout
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard", "--", *code_paths],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    ).stdout.splitlines()

    files = [line[3:].strip() for line in status if len(line) > 3]
    fingerprint_hash = hashlib.sha256(diff)
    for relative_path in untracked:
        path = os.path.join(ROOT, *relative_path.split("/"))
        with open(path, "rb") as source_file:
            fingerprint_hash.update(relative_path.encode())
            fingerprint_hash.update(b"\0")
            fingerprint_hash.update(source_file.read())
    return {
        "commit": commit,
        "dirty": bool(status),
        "dirty_files": files,
        "worktree_fingerprint": fingerprint_hash.hexdigest(),
    }


def validate_existing_collection(document: str) -> dict:
    """Verify benchmark data with read-only Qdrant and BM25 operations."""

    from app.api.dependencies.qdrant import qdrant_client
    from app.repositories.vector_repository import DOCUMENT_INDEXES
    from app.services.bm25_index import load_index
    from app.services.bm_25_service import TOKENIZER_VERSION
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    collection = qdrant_client.get_collection(settings.COLLECTION_NAME)
    vectors = collection.config.params.vectors
    if not hasattr(vectors, "size") or vectors.size != settings.EMBEDDING_DIM:
        raise RuntimeError(
            f"Collection {settings.COLLECTION_NAME!r} does not have the configured "
            f"{settings.EMBEDDING_DIM}-dimension unnamed vector."
        )
    distance = str(vectors.distance).lower()
    if not distance.endswith("cosine"):
        raise RuntimeError(f"Collection distance is {vectors.distance}, expected cosine.")

    schema = collection.payload_schema or {}
    for field, expected_type in DOCUMENT_INDEXES.items():
        actual = schema.get(field)
        actual_type = str(actual.data_type).lower() if actual else None
        if actual_type != str(expected_type.value).lower():
            raise RuntimeError(
                f"Collection payload index {field!r} is {actual_type!r}; "
                f"expected {expected_type.value!r}. No index was created."
            )

    owned_filter = Filter(must=[
        FieldCondition(key="owner_key", match=MatchValue(value=DOC_OWNER_KEY)),
        FieldCondition(key="document_name", match=MatchValue(value=document)),
    ])
    point_count = qdrant_client.count(
        settings.COLLECTION_NAME, count_filter=owned_filter, exact=True
    ).count
    if not point_count:
        raise RuntimeError(
            f"No Qdrant points for {document!r} are indexed under the configured owner scope."
        )

    point_rows = []
    offset = None
    while True:
        points, offset = qdrant_client.scroll(
            collection_name=settings.COLLECTION_NAME,
            scroll_filter=owned_filter,
            limit=256,
            offset=offset,
            with_payload=[
                "owner_key", "document_name", "page", "chunk_id",
                "parent_id", "parent_text", "text",
            ],
            with_vectors=True,
        )
        for point in points:
            payload = point.payload or {}
            vector = point.vector
            if isinstance(vector, dict):
                vector = next(iter(vector.values()), [])
            if (
                payload.get("owner_key") != DOC_OWNER_KEY
                or payload.get("document_name") != document
                or not isinstance(payload.get("page"), int)
                or not payload.get("text")
                or len(vector or []) != settings.EMBEDDING_DIM
            ):
                raise RuntimeError(
                    f"Qdrant point {point.id!r} has mismatched owner, document, page, text, or vector metadata."
                )
            point_rows.append({
                "id": str(point.id),
                "page": payload["page"],
                "chunk_id": payload.get("chunk_id"),
                "parent_id": payload.get("parent_id"),
                "parent_text": payload.get("parent_text", ""),
                "text": payload["text"],
                "vector": vector,
            })
        if offset is None:
            break

    if len(point_rows) != point_count:
        raise RuntimeError(
            f"Qdrant count changed during preflight ({point_count} counted, {len(point_rows)} scrolled)."
        )

    qdrant_hash = hashlib.sha256()
    for row in sorted(point_rows, key=lambda value: value["id"]):
        qdrant_hash.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        qdrant_hash.update(b"\n")

    bm25_index = load_index(DOC_OWNER_KEY, document)
    if bm25_index is None:
        raise RuntimeError(f"No owner-scoped BM25 index exists for {document!r}.")
    tokenizer_version = getattr(bm25_index["bm25"], "tokenizer_version", 1)
    bm25_chunks = bm25_index["chunks"]
    if tokenizer_version != TOKENIZER_VERSION:
        raise RuntimeError(
            f"BM25 tokenizer version is {tokenizer_version}; expected {TOKENIZER_VERSION}. "
            "The benchmark will not rebuild the index."
        )
    if len(bm25_chunks) != point_count:
        raise RuntimeError(
            f"BM25 index has {len(bm25_chunks)} chunks but Qdrant has {point_count} owner-scoped points."
        )
    for chunk in bm25_chunks:
        if (
            chunk.get("document") != document
            or not isinstance(chunk.get("page"), int)
            or not chunk.get("text")
        ):
            raise RuntimeError(
                "The owner-scoped BM25 index contains a chunk with mismatched document, "
                "page, or text metadata."
            )

    bm25_hash = hashlib.sha256()
    bm25_rows = [{
        "document": chunk.get("document"),
        "page": chunk.get("page"),
        "chunk_id": chunk.get("chunk_id"),
        "parent_id": chunk.get("parent_id"),
        "parent_text": chunk.get("parent_text", ""),
        "text": chunk.get("text", ""),
    } for chunk in bm25_chunks]
    for row in sorted(bm25_rows, key=lambda value: str(value["chunk_id"])):
        bm25_hash.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
        bm25_hash.update(b"\n")

    return {
        "collection": settings.COLLECTION_NAME,
        "owner_scope_fingerprint": hashlib.sha256(DOC_OWNER_KEY.encode()).hexdigest(),
        "document": document,
        "owned_point_count": point_count,
        "bm25_chunk_count": len(bm25_chunks),
        "vector_size": vectors.size,
        "distance": str(vectors.distance),
        "qdrant_content_sha256": qdrant_hash.hexdigest(),
        "bm25_content_sha256": bm25_hash.hexdigest(),
    }


def experiment_metadata(
    data: dict,
    names: list[str],
    seed: int = 0,
    temperature: float = 0,
    retrieval_only: bool = False,
    index_preflight: dict | None = None,
) -> dict:
    """Capture non-secret, answer-affecting settings and run provenance."""

    from app.services.query_router import CONFIGS as QUERY_TYPE_CONFIGS

    dataset_path = os.path.join(ROOT, "benchmarks", "docqa", "dataset.json")
    with open(dataset_path, "rb") as dataset_file:
        dataset_sha256 = hashlib.sha256(dataset_file.read()).hexdigest()

    provider_configuration = {
        "provider": settings.LLM_PROVIDER,
        "model": settings.LLM_MODEL,
        "verifier_provider": settings.VERIFIER_PROVIDER or settings.LLM_PROVIDER,
        "verifier_model": settings.VERIFIER_MODEL or settings.LLM_MODEL,
    }
    embedding_model = settings.EMBEDDING_MODEL
    reranker_model = (
        settings.FASTEMBED_RERANKER_MODEL
        if settings.RERANKER_PROVIDER == "fastembed"
        else settings.CROSS_ENCODER_MODEL
    )
    retrieval_configuration = {
        "query_type_configs": QUERY_TYPE_CONFIGS,
        "hybrid_candidate_pool": architectures.POOL,
        "architectures": {
            name: {
                "description": architectures.ARCHITECTURES[name][0],
                "settings_overrides": architectures.ARCHITECTURES[name][2],
            }
            for name in names
        },
    }
    chunk_configuration = {
        "parent_size": settings.PARENT_CHUNK_SIZE,
        "parent_overlap": settings.PARENT_OVERLAP,
        "child_size": settings.CHILD_CHUNK_SIZE,
        "child_overlap": settings.CHILD_OVERLAP,
    }
    confidence_thresholds = {
        "stop": settings.STOP_CONFIDENCE,
        "extra_batches": settings.MAX_EXTRA_BATCHES,
        "weights": {
            "model": settings.CONF_W_MODEL,
            "similarity": settings.CONF_W_SIMILARITY,
            "spread": settings.CONF_W_SPREAD,
        },
    }
    memory_configuration = {
        "recall_mode": settings.MEMORY_RECALL_MODE,
        "state_enabled": settings.MEMORY_STATE_ENABLED,
        "turn_budget": settings.MEMORY_BUDGET_TOKENS,
        "context_budget": settings.MEMORY_CONTEXT_TOKENS,
        "snapshot_top_k": settings.SMS_TOP_K,
        "minimum_similarity": settings.SMS_MIN_SIMILARITY,
        "snapshot_integrity_check": settings.SNAPSHOT_VERIFY_ON_READ,
        "reconstruction_model": settings.RECONSTRUCTION_MODEL or settings.LLM_MODEL,
        "lambda_beta": settings.LAMBDA_BETA,
        "lambda_theta": settings.LAMBDA_THETA,
        "evidence_limit": settings.EVIDENCE_MAX_CHARS,
    }
    owner_fingerprint = hashlib.sha256(DOC_OWNER_KEY.encode()).hexdigest()
    git_state = _git_state()
    answer_config = {
        "git_commit": git_state["commit"],
        "worktree_fingerprint": git_state["worktree_fingerprint"],
        "dataset_sha256": dataset_sha256,
        "index_preflight": index_preflight or {},
        "seed": seed,
        "retrieval_only": retrieval_only,
        "provider_configuration": provider_configuration,
        "reasoning_effort": settings.LLM_REASONING_EFFORT,
        "max_retries": settings.LLM_MAX_RETRIES,
        "request_timeout_seconds": settings.LLM_REQUEST_TIMEOUT_SECONDS,
        "embedding_model": embedding_model,
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_dimensions": settings.EMBEDDING_DIM,
        "reranker_model": reranker_model,
        "reranker_provider": settings.RERANKER_PROVIDER,
        "drop_unverified_answers": settings.DROP_UNVERIFIED_ANSWERS,
        "qdrant_collection": settings.COLLECTION_NAME,
        "owner_scope_fingerprint": owner_fingerprint,
        "chunk_configuration": chunk_configuration,
        "retrieval_configuration": retrieval_configuration,
        "confidence_thresholds": confidence_thresholds,
        "memory_configuration": memory_configuration,
        "temperature": temperature,
        "request_rate_limit": settings.LLM_REQUESTS_PER_MINUTE,
    }

    timestamp = datetime.now(timezone.utc).isoformat()
    return {
        "document": data["document"],
        "model": settings.LLM_MODEL,
        "started": timestamp,
        "timestamp": timestamp,
        "commit": git_state["commit"],
        "provider_configuration": provider_configuration,
        "embedding_model": embedding_model,
        "reranker_model": reranker_model,
        "qdrant_collection": settings.COLLECTION_NAME,
        "owner_scope_fingerprint": owner_fingerprint,
        "chunk_configuration": chunk_configuration,
        "retrieval_configuration": retrieval_configuration,
        "confidence_thresholds": confidence_thresholds,
        "memory_configuration": memory_configuration,
        "temperature": temperature,
        "reasoning_effort": settings.LLM_REASONING_EFFORT,
        "request_rate_limit": settings.LLM_REQUESTS_PER_MINUTE,
        "retrieval_only": retrieval_only,
        "seed": seed,
        "dataset": {"sha256": dataset_sha256, "questions": len(data["questions"])},
        "git": git_state,
        "answer_config": answer_config,
        "retry_policy": {
            "retry_statuses": ["failed", "rate_limited", "pending", "skipped"],
            "attempts_per_invocation": 1,
            "reuse_success_only_when_result_key_matches": True,
        },
    }


def result_cache_key(arch: str, item: dict, config: dict) -> str:
    encoded = json.dumps(
        {"architecture": arch, "question": item, "configuration": config},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def select_questions(
    questions: list[dict],
    limit: int | None = None,
    sample: int | None = None,
    question_ids: str | None = None,
) -> list[dict]:
    if question_ids:
        if limit is not None or sample is not None:
            raise ValueError("--question-ids cannot be combined with --limit or --sample")
        requested = [value.strip() for value in question_ids.split(",") if value.strip()]
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("--question-ids must contain unique question IDs")
        by_id = {item["id"]: item for item in questions}
        missing = [question_id for question_id in requested if question_id not in by_id]
        if missing:
            raise ValueError(f"unknown question ID(s): {', '.join(missing)}")
        return [by_id[question_id] for question_id in requested]

    selected = questions[:limit] if limit is not None else questions
    if sample is not None:
        if sample < 1 or sample > len(selected):
            raise ValueError(f"--sample must be between 1 and {len(selected)}")
        return [selected[int(i * len(selected) / sample)] for i in range(sample)]
    return selected


def completed_result_keys(rows: list[dict]) -> set[tuple[str, str, str]]:
    return {
        (row["arch"], row["id"], row["result_key"])
        for row in rows
        if row.get("status") == "success" and row.get("result_key")
    }


def resume_output_path(source: str, output: str | None) -> str:
    source = os.path.abspath(source)
    if output:
        destination = os.path.abspath(output)
        if destination != source:
            if os.path.exists(destination):
                raise FileExistsError(f"refusing to overwrite existing output: {output}")
            return output
    directory, filename = os.path.split(source)
    stem, extension = os.path.splitext(filename)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return os.path.join(directory, f"{stem}.resume-{stamp}{extension or '.json'}")


def ensure_new_output_paths(result_path: str) -> None:
    report_path = os.path.splitext(result_path)[0] + ".md"
    existing = [path for path in (result_path, report_path) if os.path.exists(path)]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing benchmark artifact(s): " + ", ".join(existing)
        )


def _failure_status(exc: Exception) -> str:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429 or re.search(r"\b429\b|rate.?limit|quota", str(exc), re.I):
        return "rate_limited"
    return "failed"


def ask(
    arch: str,
    item: dict,
    document: str,
    offline: bool,
    result_key: str | None = None,
    attempt: int = 1,
) -> dict:
    """One architecture answering one question; a row of the results file."""

    function = architectures.ARCHITECTURES[arch][1]
    row = {
        "arch": arch,
        "id": item["id"],
        "type": item["type"],
        "difficulty": item["difficulty"],
        "answerable": item.get("answerable", True),
        "status": "pending",
        "result_key": result_key,
        "attempt": attempt,
    }
    started = time.time()
    calls = {"n": 0, "prompt_tokens": 0, "completion_tokens": 0, "wait": 0.0, "retries": 0}
    out = None
    evaluation_verification = None
    function_error = None
    verification_error = None

    with count_llm_calls() as calls:
        try:
            out = function(item["question"], document, offline=offline)
        except Exception as exc:
            function_error = exc
        else:
            if out.get("answer") is not None:
                try:
                    evaluation_verification = verify_answer(
                        item["question"], out["answer"], out["context"]
                    )
                except Exception as exc:
                    verification_error = exc

    if function_error is not None:
        exc = function_error
        return {
            **row,
            "status": _failure_status(exc),
            "error": f"{type(exc).__name__}: {exc}",
            "retries": calls.get("retries", 0),
            "latency_seconds": round(time.time() - started, 3),
            "llm_calls": calls.get("n", 0),
            "token_usage": {
                "prompt": calls.get("prompt_tokens", 0),
                "completion": calls.get("completion_tokens", 0),
            },
        }

    if out is None:
        raise RuntimeError("benchmark architecture returned no result and no error")

    verification_parse_failed = (
        evaluation_verification is not None
        and evaluation_verification.get("reason") == "Verification parsing failed."
    )
    pages = sorted({chunk["page"] for chunk in out["chunks"] if chunk.get("page")})
    sources = build_sources(out["chunks"])
    citation_refs = build_citations(sources)
    seconds = time.time() - started
    answer = out.get("answer")
    original_answer = out.get("original_answer", answer)
    row.update(
        status=(
            _failure_status(verification_error)
            if verification_error is not None
            else "failed" if verification_parse_failed
            else "skipped" if out.get("skipped")
            else "success"
        ),
        seconds=round(seconds, 2),
        latency_seconds=round(seconds, 3),
        active_seconds=round(max(0.0, seconds - calls["wait"]), 2),
        calls=calls["n"],
        llm_calls=calls["n"],
        retries=calls.get("retries", 0),
        tokens_in=calls["prompt_tokens"],
        tokens_out=calls["completion_tokens"],
        token_usage={"prompt": calls["prompt_tokens"], "completion": calls["completion_tokens"]},
        pages=pages,
        passages=len(out["chunks"]),
        context_chars=len(out["context"]),
        context=out["context"],
        retrieved_chunks=out["chunks"],
        retrieved_sources=sources,
        citation_refs=citation_refs,
        answer=answer,
        original_answer=original_answer,
        verification=out.get("verification"),
        verification_verdict=out.get("supported"),
        architecture_unsupported_claims=out.get("unsupported_claims", []),
        evaluation_verification=evaluation_verification,
        evaluation_verification_verdict=(
            evaluation_verification.get("supported")
            if evaluation_verification is not None else None
        ),
        answer_faithful=(
            evaluation_verification.get("supported")
            if evaluation_verification is not None and not verification_parse_failed
            else None
        ),
        answer_complete=(
            evaluation_verification.get("complete")
            if evaluation_verification is not None and not verification_parse_failed
            else None
        ),
        evaluation_verification_status=(
            "parse_failed"
            if evaluation_verification
            and evaluation_verification.get("reason") == "Verification parsing failed."
            else "ok" if evaluation_verification is not None
            else "unavailable" if answer is not None
            else "not_run"
        ),
        unsupported_claims=(
            evaluation_verification.get("unsupported_claims", [])
            if evaluation_verification is not None else []
        ),
        unsupported_claim_count=(
            len(evaluation_verification.get("unsupported_claims", []))
            if evaluation_verification is not None else None
        ),
        missing_parts=(
            evaluation_verification.get("missing_parts", [])
            if evaluation_verification is not None else []
        ),
    )
    if verification_error is not None:
        row["error"] = f"{type(verification_error).__name__}: {verification_error}"
        row["error_stage"] = "evaluation_verification"
    elif verification_parse_failed:
        row["error"] = evaluation_verification.get("reason")
        row["error_stage"] = "evaluation_verification"

    for key in ("confidence", "supported", "route", "attempts", "retrieval_trace"):
        if key in out:
            row[key] = out[key]

    if answer is not None:
        answer_scores = score_answer(item, answer)
        row.update(answer_scores)
        row["answer_score"] = answer_scores.get("correct")
        row["fact_score"] = answer_scores.get("score")
        citation_scores = score_citations(item, answer, sources, citation_refs)
        row.update(citation_scores)
        row["citation_scored_answer"] = "answer"
        original_citations = score_citations(item, original_answer, sources, citation_refs)
        row["original_answer_citations"] = original_citations["answer_citations"]
        row["original_citation_metrics"] = {
            key: value
            for key, value in original_citations.items()
            if key != "answer_citations"
        }
        row["citation_ids"] = sorted({
            source_id
            for citation in citation_scores["answer_citations"]
            for source_id in citation["source_ids"]
        })
        row["cited_document_ids"] = sorted({
            document_id
            for citation in citation_scores["answer_citations"]
            for document_id in citation["document_ids"]
        })
        row["cited_page_numbers"] = sorted({
            citation["page"]
            for citation in citation_scores["answer_citations"]
            if citation["page"] is not None
        })
        row["citation_provenance"] = [
            citation["provenance"] for citation in citation_scores["answer_citations"]
        ]

    row.update(score_retrieval(item, out["context"], pages) or {})

    return row


def _refresh_status_counts(result: dict) -> None:
    latest = {}
    for row in result["rows"]:
        key = (row.get("arch"), row.get("id"), row.get("result_key"))
        prior = latest.get(key)
        if prior is None or row.get("attempt", 0) >= prior.get("attempt", 0):
            latest[key] = row

    counts = {}
    pending = []
    for key, row in latest.items():
        status = row.get("status", "failed" if row.get("error") else "success")
        counts[status] = counts.get(status, 0) + 1
        if status == "pending":
            pending.append({"arch": key[0], "id": key[1]})

    result["meta"]["question_status_counts"] = counts
    result["meta"]["pending_questions"] = pending


def main() -> None:

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archs", help="comma-separated names (default: all)")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--sample", type=int, help="an evenly spaced sample of N questions, the same for every architecture")
    parser.add_argument("--question-ids", help="comma-separated question IDs (exclusive with --limit and --sample)")
    parser.add_argument("--workers", type=int, default=1, help="questions answered in parallel")
    parser.add_argument("--retrieval-only", action="store_true", help="no LLM calls: retrieval metrics only")
    parser.add_argument("--resume", help="results file of an interrupted run")
    parser.add_argument("--out", help="results file (default benchmarks/results/docqa_<time>.json)")
    parser.add_argument("--seed", type=int, default=0, help="recorded random seed (sampling is deterministic)")
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)

    data = json.load(open(os.path.join(ROOT, "benchmarks", "docqa", "dataset.json"), encoding="utf-8"))
    try:
        questions = select_questions(
            data["questions"],
            limit=args.limit,
            sample=args.sample,
            question_ids=args.question_ids,
        )
    except ValueError as exc:
        parser.error(str(exc))

    names = args.archs.split(",") if args.archs else (architectures.RETRIEVAL_ONLY if args.retrieval_only else list(architectures.ARCHITECTURES))

    for name in names:
        if name not in architectures.ARCHITECTURES:
            sys.exit(f"unknown architecture {name!r}; choose from {', '.join(architectures.ARCHITECTURES)}")

    if args.resume and not os.path.exists(args.resume):
        parser.error(f"resume file does not exist: {args.resume}")
    index_preflight = validate_existing_collection(data["document"])
    path = (
        resume_output_path(args.resume, args.out)
        if args.resume
        else args.out or os.path.join(ROOT, "benchmarks", "results", f"docqa_{time.strftime('%Y%m%d_%H%M%S')}.json")
    )
    try:
        ensure_new_output_paths(path)
    except FileExistsError as exc:
        parser.error(str(exc))
    saved = json.load(open(args.resume, encoding="utf-8")) if args.resume else None
    result = saved or {"meta": {}, "rows": []}
    metadata = experiment_metadata(
        data,
        names,
        seed=args.seed,
        temperature=0,
        retrieval_only=args.retrieval_only,
        index_preflight=index_preflight,
    )
    result["meta"].update(metadata)
    result["meta"]["retrieval_only"] = args.retrieval_only
    result["meta"]["sample"] = args.sample
    result["meta"]["ids"] = [item["id"] for item in questions]
    result["meta"]["questions"] = len(questions)
    result["meta"]["archs"] = {
        **result["meta"].get("archs", {}),
        **{name: architectures.ARCHITECTURES[name][0] for name in names},
    }
    result["meta"]["sources"] = {
        **result["meta"].get("sources", {}),
        **{name: architectures.ARCHITECTURES[name][3] for name in names},
    }

    expected_keys = {
        (name, item["id"]): result_cache_key(name, item, metadata["answer_config"])
        for name in names
        for item in questions
    }
    result["rows"] = [
        row for row in result["rows"]
        if row.get("result_key") == expected_keys.get((row.get("arch"), row.get("id")))
    ]

    if args.retrieval_only:
        offline_llm()

    # Warm the models once so the first question's time is not the load time.
    from app.api.dependencies.embedding import get_embedding_model
    from app.api.dependencies.reranker import get_cross_encoder
    get_embedding_model(), get_cross_encoder()

    from app.services import query_service
    query_service.get_cache = lambda key: None
    query_service.set_cache = lambda key, value: None

    def save() -> None:
        _refresh_status_counts(result)
        dump_json(result, path)

    stop_on_error = False
    for name in names:

        todo = []
        for item in questions:
            result_key = expected_keys[(name, item["id"])]
            if (name, item["id"], result_key) in completed_result_keys(result["rows"]):
                continue

            existing_pending = next(
                (
                    index for index, row in enumerate(result["rows"])
                    if row.get("arch") == name
                    and row.get("id") == item["id"]
                    and row.get("result_key") == result_key
                    and row.get("status") == "pending"
                ),
                None,
            )
            matching_attempts = [
                row.get("attempt", 0)
                for row in result["rows"]
                if row.get("arch") == name
                and row.get("id") == item["id"]
                and row.get("result_key") == result_key
            ]
            attempt = max(matching_attempts, default=0) + (0 if existing_pending is not None else 1)
            if existing_pending is None:
                existing_pending = len(result["rows"])
                result["rows"].append({
                    "arch": name,
                    "id": item["id"],
                    "status": "pending",
                    "result_key": result_key,
                    "attempt": attempt,
                })
            todo.append((item, result_key, attempt, existing_pending))

        save()
        print(f"== {name}: {architectures.ARCHITECTURES[name][0]} ({len(todo)} questions)", flush=True)
        previous = architectures.apply_settings(architectures.ARCHITECTURES[name][2])

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                work = pool.map(
                    lambda task: ask(
                        name,
                        task[0],
                        data["document"],
                        args.retrieval_only,
                        result_key=task[1],
                        attempt=task[2],
                    ),
                    todo,
                )
                for (item, _key, _attempt, row_index), row in zip(todo, work):
                    result["rows"][row_index] = row
                    save()
                    flag = "ERROR " + row["error"] if "error" in row else ("OK  " if row.get("correct") else "    ") if "correct" in row else ""
                    print(f"  {item['id']} {item['type']:<13} {row.get('seconds', 0):>6.1f}s  calls {row.get('calls', 0):>2}  {flag}", flush=True)
                    if row["status"] in {"failed", "rate_limited", "skipped"}:
                        result["meta"]["stopped_on_non_success"] = {
                            "arch": name,
                            "id": item["id"],
                            "status": row["status"],
                        }
                        stop_on_error = True
                        break
        finally:
            architectures.apply_settings(previous)
        if stop_on_error:
            break

    if stop_on_error:
        result["meta"]["stopped_at"] = datetime.now(timezone.utc).isoformat()
    else:
        result["meta"]["finished"] = datetime.now(timezone.utc).isoformat()
    save()
    report = write_report(result, os.path.splitext(path)[0] + ".md")
    print(f"\nResults: {path}\nReport:  {report}")
    if stop_on_error:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
