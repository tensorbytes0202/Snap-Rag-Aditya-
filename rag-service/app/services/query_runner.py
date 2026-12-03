"""Retrieval flow shared by the batch and the streaming query:

    plan -> for every search query: dense search + BM25 -> RRF fusion -> rerank
         -> merge the per-query rankings round-robin

`on_step(message, **detail)` is an optional progress callback. The streaming
path uses it to report progress; the batch path leaves it out.
"""

import logging
from dataclasses import dataclass, field, replace

from app.services.bm_25_service import bm25_search
from app.services.hyde_service import generate_hyde
from app.services.query_planner import MAX_SUBQUERIES
from app.services.reranker_services import rerank_chunks
from app.services.retrieval_pipeline import (
    HYDE_MAX_WORDS,
    build_sources,
    retrieve_chunks,
    run_retrieval_pipeline,
)
from app.services.rrf_service import candidate_identity, rrf_fusion


_log = logging.getLogger(__name__)

# A question with several topics gets one ranking per topic. Each topic
# contributes its PER_QUERY best chunks, so one dominant topic cannot crowd
# the others out; MAX_PASSAGES bounds the context handed to the LLM. A
# one-topic question reads the first batch its intent asks for (query_router).
PER_QUERY = 3
MAX_PASSAGES = 18

# Fused candidates per query that the cross-encoder actually scores.
RERANK_POOL = 20

# Most candidates a wide search asks each index for.
WIDE_LIMIT = 40

# Smallest candidate pool handed to the cross-encoder. Dense similarity is
# only a rough first cut (a "test succeeded" page can score below every
# config page for "what proves it works?"), so retrieve wide and let the
# reranker pick the TOP_K. Reranking ~30 short chunks costs well under 1s.
MIN_DENSE_CANDIDATES = 20
MIN_BM25_CANDIDATES = 10

_DENSE_KEYS = ("text", "parent_text", "page", "document", "chunk_id", "parent_id", "vector_score")


def _trace_candidate(chunk: dict, rank: int) -> dict:
    scores = {
        key: float(chunk[key])
        for key in ("vector_score", "bm25_score", "rrf_score", "rerank_score")
        if isinstance(chunk.get(key), (int, float))
    }
    sources = list(chunk.get("retrieval_sources") or [])
    if not sources and chunk.get("retrieval_type"):
        sources = [chunk["retrieval_type"]]
    return {
        "rank": rank,
        "document": _document(chunk),
        "page": chunk.get("page"),
        "chunk_id": chunk.get("chunk_id"),
        "parent_id": chunk.get("parent_id"),
        "child_id": chunk.get("child_id"),
        "retrieval_sources": sources,
        "scores": scores,
    }


def _excluded_candidates(candidates: list, kept: list, reason: str) -> list:
    kept_ids = {candidate_identity(chunk) for chunk in kept}
    return [
        {**_trace_candidate(chunk, rank), "reason": reason}
        for rank, chunk in enumerate(candidates, start=1)
        if candidate_identity(chunk) not in kept_ids
    ]


@dataclass
class Retrieval:

    rewritten_question: str
    query_type: str
    config: dict
    results: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    bm25_chunks: list = field(default_factory=list)
    hybrid_chunks: list = field(default_factory=list)
    ranked_chunks: list = field(default_factory=list)
    limit: int = 5
    # The query plan, so a retry can reuse it instead of planning again.
    plan: dict = field(default_factory=dict)
    trace: dict = field(default_factory=dict)

    def deeper(self, step: int) -> "Retrieval | None":
        """The next batch: the same ranking read `step` passages further (no new
        search). None when the ranking or MAX_PASSAGES is used up."""

        limit = min(MAX_PASSAGES, len(self.ranked_chunks), self.limit + step)

        if limit <= self.limit:
            return None

        deeper = replace(self, limit=limit)
        deeper.sources = build_sources(deeper.top_chunks)

        return deeper

    @property
    def top_chunks(self) -> list:
        return self.ranked_chunks[:self.limit]

    @property
    def top_context(self) -> str:
        """Small-to-big: children are matched, but the LLM reads each top
        chunk's parent, so facts split across sibling children (e.g. two
        screenshots on one page) arrive together. Parents are deduplicated
        in rank order; a chunk without a parent falls back to its own text."""

        passages = list(dict.fromkeys(
            f"[Source: {_document(chunk)}, PDF page {chunk.get('page')}]\n"
            + (chunk.get("parent_text") or chunk["text"])
            for chunk in self.top_chunks
        ))

        return "\n\n".join(passages)

    def trace_snapshot(self) -> dict:
        if not self.trace:
            return {}
        return {
            **self.trace,
            "context_selection": self.context_selection_trace(),
        }

    def context_selection_trace(self) -> dict:
        selected = []
        excluded = []
        seen_passages = {}
        for rank, chunk in enumerate(self.top_chunks, start=1):
            passage = (
                f"[Source: {_document(chunk)}, PDF page {chunk.get('page')}]\n"
                + (chunk.get("parent_text") or chunk["text"])
            )
            if passage in seen_passages:
                excluded.append({
                    **_trace_candidate(chunk, rank),
                    "reason": "duplicate_context_passage",
                    "kept_candidate_id": seen_passages[passage],
                })
                continue
            candidate = _trace_candidate(chunk, rank)
            seen_passages[passage] = candidate.get("chunk_id")
            selected.append(candidate)

        for rank, chunk in enumerate(self.ranked_chunks[self.limit:], start=self.limit + 1):
            excluded.append({
                **_trace_candidate(chunk, rank),
                "reason": "context_passage_limit",
            })

        return {
            "limit": self.limit,
            "selected": selected,
            "excluded": excluded,
            "final_pages": sorted({
                item["page"] for item in selected if item.get("page") is not None
            }),
        }


def _document(item: dict):

    metadata = item.get("metadata", {})

    return (
        item.get("document")
        or item.get("document_name")
        or metadata.get("document")
        or metadata.get("document_name")
    )


def _parent_key(chunk: dict) -> tuple:

    return (_document(chunk), chunk.get("page"), chunk.get("parent_id"))


def _merge_rankings(rankings: list[list], excluded: list | None = None) -> list:
    """Round-robin over the per-query rankings (best of every query first),
    keeping one chunk per parent passage."""

    merged = []
    seen = {}

    for rank in range(max(map(len, rankings), default=0)):

        for query_index, ranking in enumerate(rankings):

            if rank >= len(ranking):
                continue

            chunk = ranking[rank]

            parent_key = _parent_key(chunk)
            if parent_key in seen:
                if excluded is not None:
                    excluded.append({
                        **_trace_candidate(chunk, rank + 1),
                        "reason": "duplicate_parent",
                        "query_index": query_index,
                        "kept_candidate_id": seen[parent_key],
                    })
                continue

            seen[parent_key] = chunk.get("chunk_id")

            merged.append(chunk)

    return merged


def run_retrieval(
    question: str,
    active_document: str | None = None,
    on_step=None,
    *,
    owner_key: str,
    plan: dict | None = None,
    extra_queries=(),
    wide: bool = False,
    capture_trace: bool = False,
) -> Retrieval:
    """Stops early when nothing is found: `results` is empty if dense search
    found nothing, `ranked_chunks` is empty if nothing survived reranking.

    The keyword arguments are for a fresh search when the confidence check wants
    more evidence than the current ranking holds (see abrag): `plan` reuses an
    earlier plan, `extra_queries` adds search queries, `wide` searches twice as
    deep, reads more passages and adds a HyDE passage.

    `owner_key` (required) scopes every search -- dense and BM25 -- to that
    user's own documents."""

    step = on_step or (lambda message, **detail: None)

    if plan is None:
        pipeline = run_retrieval_pipeline(question, force_hyde=wide)
    elif wide and not plan.get("hyde"):
        pipeline = {**plan, "hyde": generate_hyde(" ".join(question.split()[:HYDE_MAX_WORDS]))}
    else:
        pipeline = plan

    metadata = dict(pipeline["metadata"])
    extra_queries = list(extra_queries)
    subqueries = list(dict.fromkeys([*pipeline["subqueries"], *extra_queries]))[:MAX_SUBQUERIES]
    spread = 2 if wide else 1
    config = {
        **pipeline["config"],
        "dense_top_k": min(WIDE_LIMIT, spread * max(pipeline["config"]["dense_top_k"], MIN_DENSE_CANDIDATES)),
        "bm25_top_k": min(WIDE_LIMIT, spread * max(pipeline["config"]["bm25_top_k"], MIN_BM25_CANDIDATES)),
    }

    if active_document:
        metadata["document_name"] = active_document

    found = Retrieval(subqueries, pipeline["query_type"], config, plan=pipeline)
    if capture_trace:
        found.trace = {
            "original_query": question,
            "plan": {
                "query_type": pipeline["query_type"],
                "subqueries": list(pipeline["subqueries"]),
                "hyde_query": pipeline.get("hyde"),
                "extra_queries": extra_queries,
                "effective_subqueries": subqueries,
                "metadata_filters": metadata,
                "retrieval_config": config,
            },
            "query_stages": [],
        }

    step("Understood the question", rewritten=found.rewritten_question, kind=found.query_type)

    step("Running dense + keyword retrieval", queries=len(subqueries))

    rankings = []

    for subquery in subqueries:

        # HyDE (short questions only) widens the dense search, never BM25.
        dense_searches = [] if capture_trace else None
        trace_options = {"trace": dense_searches} if capture_trace else {}
        dense_before_document_filter = retrieve_chunks(
            [subquery, pipeline["hyde"]] if pipeline["hyde"] else [subquery], metadata, config,
            owner_key=owner_key,
            **trace_options,
        )

        dense = dense_before_document_filter
        if active_document:
            dense = [r for r in dense if _document(r) == active_document]

        found.results = found.results + [r for r in dense if r not in found.results]

        dense_chunks = [
            {**{key: result.get(key) for key in _DENSE_KEYS}, "retrieval_type": "dense"}
            for result in dense
        ]

        bm25_chunks = [
            {**chunk, "retrieval_type": "bm25", "bm25_score": float(score)}
            for chunk, score in bm25_search(
                query=subquery,
                document_name=metadata.get("document_name"),
                top_k=config["bm25_top_k"],
                owner_key=owner_key,
            )
            if not active_document or _document(chunk) == active_document
        ]

        found.bm25_chunks += bm25_chunks

        hybrid = rrf_fusion(dense_chunks, bm25_chunks)

        found.hybrid_chunks += hybrid

        reranker_limit = RERANK_POOL * spread
        reranker_input = hybrid[:reranker_limit]
        reranked = rerank_chunks(subquery, reranker_input)
        rankings.append(reranked)

        if capture_trace:
            found.trace["query_stages"].append({
                "query": subquery,
                "dense_searches": dense_searches,
                "dense_candidates": [
                    _trace_candidate(chunk, rank)
                    for rank, chunk in enumerate(dense_chunks, start=1)
                ],
                "bm25_candidates": [
                    _trace_candidate(chunk, rank)
                    for rank, chunk in enumerate(bm25_chunks, start=1)
                ],
                "rrf_candidates": [
                    _trace_candidate(chunk, rank)
                    for rank, chunk in enumerate(hybrid, start=1)
                ],
                "reranker_input": [
                    _trace_candidate(chunk, rank)
                    for rank, chunk in enumerate(reranker_input, start=1)
                ],
                "reranked_output": [
                    _trace_candidate(chunk, rank)
                    for rank, chunk in enumerate(reranked, start=1)
                ],
                "excluded": {
                    "active_document_filter": _excluded_candidates(
                        dense_before_document_filter, dense, "active_document_filter"
                    ),
                    "fusion": _excluded_candidates(
                        [*dense_chunks, *bm25_chunks], hybrid, "not_present_after_fusion"
                    ),
                    "reranker_pool": _excluded_candidates(
                        hybrid, reranker_input, "reranker_pool_limit"
                    ),
                    "reranker_output": _excluded_candidates(
                        reranker_input, reranked, "not_returned_by_reranker"
                    ),
                },
            })

    if not found.hybrid_chunks:
        _log.info("Dense and BM25 retrieval found nothing for active document: %s", active_document)
        step("Dense and keyword retrieval found nothing")
        if capture_trace:
            found.trace["merged_candidates"] = []
            found.trace["merge_exclusions"] = []
        return found

    if found.results:
        step("Dense retrieval found chunks", count=len(found.results))
    else:
        step("Keyword retrieval found chunks", count=len(found.bm25_chunks))

    step("Re-ranking with cross-encoder")

    merge_exclusions = [] if capture_trace else None
    found.ranked_chunks = _merge_rankings(rankings, merge_exclusions)

    per_query = PER_QUERY if len(subqueries) > 1 else config["passages"]
    found.limit = min(MAX_PASSAGES, (per_query + (2 if wide else 0)) * len(subqueries))

    # Citations name the pages the LLM actually reads, not every dense hit.
    found.sources = build_sources(found.top_chunks)
    if capture_trace:
        found.trace["merged_candidates"] = [
            _trace_candidate(chunk, rank)
            for rank, chunk in enumerate(found.ranked_chunks, start=1)
        ]
        found.trace["merge_exclusions"] = merge_exclusions

    _log.info(
        "Queries=%d Dense=%d BM25=%d Hybrid=%d Reranked=%d Context=%d",
        len(subqueries), len(found.results), len(found.bm25_chunks),
        len(found.hybrid_chunks), len(found.ranked_chunks), len(found.top_chunks),
    )

    return found
