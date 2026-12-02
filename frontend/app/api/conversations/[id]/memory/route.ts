import { NextResponse } from "next/server";
import { handle, requireUser } from "@/lib/api";
import { getOwnedConversation } from "@/lib/conversations";
import { rag, RagError } from "@/services/rag";

type Ctx = { params: Promise<{ id: string }> };

/**
 * The RAG service's memory for this conversation: the context-quality log,
 * hash-chained snapshots, and the verified conversation state with the
 * hand-off document. Empty until the first answer creates the chat.
 */
export const GET = handle<Ctx>(async (_request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const conversation = await getOwnedConversation(user.id, id);

  if (!conversation.backendChatId) {
    return NextResponse.json({ available: false, cqm: [], snapshots: [], state: [], stateVersions: 0, handoff: "" });
  }

  try {
    const [memory, handoff] = await Promise.all([
      rag.chatMemory(user.id, conversation.backendChatId),
      rag.chatHandoff(user.id, conversation.backendChatId),
    ]);

    return NextResponse.json({
      available: true,
      cqm: memory.cqm,
      snapshots: memory.snapshots,
      state: memory.state,
      stateVersions: memory.state_versions,
      handoff: handoff.handoff,
    });
  } catch (error) {
    if (error instanceof RagError && error.status === 404) {
      return NextResponse.json({ available: false, cqm: [], snapshots: [], state: [], stateVersions: 0, handoff: "" });
    }
    throw error;
  }
});
