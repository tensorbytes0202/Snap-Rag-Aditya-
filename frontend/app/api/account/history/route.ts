import { NextResponse } from "next/server";
import { handle, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { rag } from "@/services/rag";

/** Deletes every conversation of the caller, here and in the RAG service. */
export const DELETE = handle(async () => {
  const user = await requireUser();

  const chats = await db.conversation.findMany({
    where: { userId: user.id, backendChatId: { not: null } },
    select: { backendChatId: true },
  });

  const results = await Promise.allSettled(chats.map((c) => rag.deleteChat(user.id, c.backendChatId!)));
  const failed = results.filter((r) => r.status === "rejected").length;
  if (failed) console.warn(`Could not delete ${failed} RAG service chat(s) while clearing history`);

  const { count } = await db.conversation.deleteMany({ where: { userId: user.id } });

  return NextResponse.json({ deleted: count });
});
