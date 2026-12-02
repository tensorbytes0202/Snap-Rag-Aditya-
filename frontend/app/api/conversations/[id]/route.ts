import { NextResponse } from "next/server";
import { handle, parseBody, requireUser } from "@/lib/api";
import { getOwnedConversation } from "@/lib/conversations";
import { db } from "@/lib/db";
import { conversationPatchSchema } from "@/lib/validators";
import { rag, RagError } from "@/services/rag";

type Ctx = { params: Promise<{ id: string }> };

export const GET = handle<Ctx>(async (_request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const conversation = await getOwnedConversation(user.id, id);

  const messages = await db.message.findMany({
    where: { conversationId: conversation.id },
    orderBy: [{ createdAt: "asc" }, { id: "asc" }],
    include: { feedback: { where: { userId: user.id }, select: { rating: true, comment: true } } },
  });

  return NextResponse.json({
    conversation: {
      id: conversation.id,
      title: conversation.title,
      documentName: conversation.documentName,
      archivedAt: conversation.archivedAt,
      createdAt: conversation.createdAt,
      updatedAt: conversation.updatedAt,
      hasMemory: Boolean(conversation.backendChatId),
    },
    messages: messages.map((m) => ({
      id: m.id,
      role: m.role,
      content: m.content,
      createdAt: m.createdAt,
      metadata: m.metadata,
      feedback: m.feedback[0]?.rating ?? null,
    })),
  });
});

export const PATCH = handle<Ctx>(async (request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const patch = await parseBody(request, conversationPatchSchema);
  await getOwnedConversation(user.id, id);

  const updated = await db.conversation.update({
    where: { id },
    data: {
      ...(patch.title !== undefined ? { title: patch.title } : {}),
      ...(patch.archived !== undefined ? { archivedAt: patch.archived ? new Date() : null } : {}),
    },
    select: { id: true, title: true, archivedAt: true, updatedAt: true },
  });

  return NextResponse.json({ conversation: updated });
});

export const DELETE = handle<Ctx>(async (_request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const conversation = await getOwnedConversation(user.id, id);

  // Remove the RAG service's copy first (turn log, snapshots, state). If it is
  // already gone or the service is down the chat is still deleted here; the
  // service-side files are internal and unreachable without this record.
  if (conversation.backendChatId) {
    try {
      await rag.deleteChat(user.id, conversation.backendChatId);
    } catch (error) {
      if (!(error instanceof RagError && error.status === 404)) {
        console.warn("Could not delete the RAG service chat", conversation.backendChatId, error);
      }
    }
  }

  await db.conversation.delete({ where: { id } });

  return NextResponse.json({ deleted: id });
});
