"""Shared document retrieval and conversation-memory orchestration."""

from app.core.identity import owner_key as owner_key_of
from app.services.memory_retriever import recall_memory
from app.services.query_runner import run_retrieval
from app.utils.parallel import run_parallel


def retrieve_context(
    question: str,
    active_document: str | None,
    session: tuple[str, str] | None,
    user_id: str,
    *,
    on_retrieval_step=None,
    on_memory_start=None,
    on_retrieval_complete=None,
):
    """Run document retrieval and optional chat-memory recall concurrently."""

    def retrieve():
        if on_retrieval_step is None:
            found = run_retrieval(question, active_document, owner_key=owner_key_of(user_id))
        else:
            found = run_retrieval(
                question,
                active_document,
                on_retrieval_step,
                owner_key=owner_key_of(user_id),
            )
        if on_retrieval_complete:
            on_retrieval_complete(found)
        return found

    def recall():
        if not session:
            return None
        if on_memory_start:
            on_memory_start()
        return recall_memory(*session, question, active_document)

    return run_parallel(retrieve, recall)
