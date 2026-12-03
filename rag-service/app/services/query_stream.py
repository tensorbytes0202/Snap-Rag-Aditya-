"""Stream answer tokens and verification events without a graph dependency."""

import contextvars
import logging
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, Queue

from app.core import metrics
from app.core.config import settings
from app.core.identity import owner_key as owner_key_of
from app.services.abrag import run_batches
from app.services.answering import check_answer, full_context, make_attempt, present_answer
from app.services.generation_service import stream_answer
from app.services.memory_retriever import finalize_memory, memory_block
from app.services.query_context import retrieve_context
from app.services.query_runner import run_retrieval
from app.services.retrieval_pipeline import build_citations, source_previews


_log = logging.getLogger(__name__)


def stream_query(question: str, active_document: str | None = None, history=None, session=None, *, user_id: str):
    """Stream progress and tokens while retrieval and memory recall run concurrently."""
    events = Queue()

    def emit(event):
        events.put(event)

    def on_retrieval_step(message, **detail):
        emit({"type": "step", "message": message, **({"detail": detail} if detail else {})})

    def on_memory_start():
        emit({"type": "step", "message": "Recalling verified memory of earlier turns"})

    def on_retrieval_complete(found):
        if found.ranked_chunks:
            emit({
                "type": "citations",
                "citations": build_citations(found.sources),
                "sources": source_previews(found.sources),
            })

    with ThreadPoolExecutor(max_workers=1) as pool:
        context = contextvars.copy_context()
        future = pool.submit(
            context.run,
            retrieve_context,
            question,
            active_document,
            session,
            user_id,
            on_retrieval_step=on_retrieval_step,
            on_memory_start=on_memory_start,
            on_retrieval_complete=on_retrieval_complete,
        )

        while not future.done() or not events.empty():
            try:
                yield events.get(timeout=0.05)
            except Empty:
                continue

        try:
            found, recalled_memory = future.result()
        except Exception as exc:
            _log.warning("Stream retrieval or memory recall failed: %s", exc)
            yield {"type": "error", "message": str(exc)}
            return

    memory = finalize_memory(recalled_memory, found.top_context)

    if not found.ranked_chunks and not memory_block(memory).strip():
        yield {
            "type": "error",
            "message": "No relevant information found in the selected document or conversation memory.",
            "memory_status": "reconstruction_failed" if memory and memory.get("error") else "empty",
        }
        return

    if not found.ranked_chunks:
        yield {"type": "citations", "citations": [], "sources": []}

    if memory is not None:
        yield {
            "type": "step",
            "message": "Memory recalled",
            "detail": {
                "lambda": memory["lambda"],
                "snapshots": len(memory["snapshots"]),
                "sentences": len(memory["sentences"]),
                "state_items": memory.get("state_items", 0),
                "snapshot_refs": memory.get("snapshots", []),
                "sentence_sources": sorted({
                    item.get("source") for item in memory["sentences"] if item.get("source")
                }),
            },
        }

    context = full_context(found, memory)
    yield {"type": "step", "message": "Generating answer with LLM"}

    tokens = []
    try:
        for token in stream_answer(question, context, found.query_type, history):
            tokens.append(token)
            yield {"type": "token", "token": token}
    except Exception as exc:
        _log.warning("Stream generation error: %s", exc)
        yield {"type": "error", "message": str(exc)}
        return

    answer = "".join(tokens)
    if not answer:
        return

    yield {"type": "step", "message": "Verifying the answer"}
    try:
        first = check_answer(question, answer, found, memory, "initial")
    except Exception as exc:
        _log.warning("Stream verification failed: %s", exc)
        return

    yield {
        "type": "verification",
        "supported": first.supported,
        "complete": first.complete,
        "missing_parts": first.verification.get("missing_parts", []),
        "confidence": first.confidence,
        "signals": first.signals,
        "verification": first.verification,
    }

    if (
        first.supported
        and first.complete
        and first.confidence >= settings.STOP_CONFIDENCE
    ):
        return

    yield {
        "type": "step",
        "message": "Confidence is low; reading more evidence",
        "detail": {"confidence": first.confidence},
    }

    try:
        best, attempts = run_batches(
            question,
            first,
            lambda **overrides: run_retrieval(
                question, active_document, owner_key=owner_key_of(user_id), **overrides
            ),
            lambda deeper, strategy: make_attempt(question, deeper, memory, history, strategy),
        )
    except Exception as exc:
        _log.warning("Stream extra batches failed: %s", exc)
        return

    if best is not first or not best.supported or not best.complete:
        if best is not first:
            metrics.inc("snaprag_revised_answers_total")
        yield {
            "type": "revised",
            "answer": present_answer(best),
            "supported": best.supported,
            "complete": best.complete,
            "missing_parts": best.verification.get("missing_parts", []),
            "confidence": best.confidence,
            "signals": best.signals,
            "citations": build_citations(best.found.sources),
            "sources": source_previews(best.found.sources),
            "attempts": attempts,
        }
