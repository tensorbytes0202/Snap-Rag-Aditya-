"""Generate, check and present an answer: the pieces the batch and the streaming
query share around the AB-RAG loop (see abrag).
"""

from app.core.config import settings
from app.services.abrag import Attempt, score_answer
from app.services.generation_service import generate_answer
from app.services.memory_retriever import memory_block
from app.services.verification_service import verify_answer


UNVERIFIED_ANSWER = (
    "⚠️ The generated answer "
    "could not be fully verified "
    "from the retrieved document."
)


def full_context(found, memory) -> str:
    """Document passages plus the memory block."""

    return found.top_context + memory_block(memory)


def memory_texts(memory) -> list[str]:
    """The verified memory an answer may be drawn from (evidence for S2)."""

    if not memory:
        return []

    return [item["text"] for item in memory["sentences"]] + ([memory["state_text"]] if memory.get("state_text") else [])


def check_answer(question: str, answer: str, found, memory, strategy: str) -> Attempt:
    """Verify `answer` against the fused context and score it."""

    verification = verify_answer(question, answer, full_context(found, memory))
    confidence, signals = score_answer(found, answer, verification, memory_texts(memory))

    return Attempt(strategy, answer, verification, confidence, found, signals)


def make_attempt(question: str, found, memory, history, strategy: str) -> Attempt:
    """One full attempt: generate from the fused context, then check it."""

    answer = generate_answer(question, full_context(found, memory), found.query_type, history)

    return check_answer(question, answer, found, memory, strategy)


def flag_unverified(answer: str, verification: dict) -> str:
    """Keep the answer, but say which statements the verifier could not
    confirm from the retrieved text."""

    claims = verification.get("unsupported_claims")
    missing = verification.get("missing_parts")

    details = (
        [claim for claim in claims if isinstance(claim, str)]
        if isinstance(claims, list) else []
    )
    if isinstance(missing, list):
        details.extend(f"Missing requested part: {part}" for part in missing if isinstance(part, str))
    listed = "\n".join(f"- {detail}" for detail in details)

    return (
        f"{answer}\n\n---\n"
        "⚠️ This answer could not be fully confirmed or completed from the retrieved text"
        + (f":\n{listed}" if listed else ".")
    )


def flag_incomplete(answer: str, verification: dict) -> str:
    missing = verification.get("missing_parts")
    listed = (
        "\n".join(f"- {part}" for part in missing if isinstance(part, str))
        if isinstance(missing, list) else ""
    )
    return (
        f"{answer}\n\n---\n"
        "⚠️ This answer is incomplete because requested details were not recovered"
        + (f":\n{listed}" if listed else ".")
    )


def present_answer(attempt: Attempt) -> str:
    """Show supported complete answers plainly; flag incomplete or unsupported ones."""

    if not attempt.supported:
        return UNVERIFIED_ANSWER if settings.DROP_UNVERIFIED_ANSWERS else flag_unverified(attempt.answer, attempt.verification)

    if not attempt.complete:
        return flag_incomplete(attempt.answer, attempt.verification)

    return attempt.answer
