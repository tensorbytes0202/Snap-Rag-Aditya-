import "server-only";

import { db } from "@/lib/db";
import { HttpError } from "@/lib/api";

/**
 * The conversation if `userId` owns it. Someone else's conversation is
 * reported as missing (404), never forbidden, so ids cannot be probed.
 */
export async function getOwnedConversation(userId: string, id: string) {
  const conversation = await db.conversation.findFirst({ where: { id, userId } });
  if (!conversation) throw new HttpError(404, "Conversation not found.");
  return conversation;
}

export function conversationTitle(question: string) {
  const oneLine = question.replace(/\s+/g, " ").trim();
  return oneLine.length > 60 ? oneLine.slice(0, 57).trimEnd() + "…" : oneLine || "New chat";
}

export const conversationSelect = {
  id: true,
  title: true,
  documentName: true,
  createdAt: true,
  updatedAt: true,
  archivedAt: true,
  backendChatId: true,
} as const;
