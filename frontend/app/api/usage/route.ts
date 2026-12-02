import { NextResponse } from "next/server";
import { handle, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { rag, RagError } from "@/services/rag";

const DAYS = 14;

/**
 * Real usage numbers, all read from the database (and the RAG service for the
 * quota state). Nothing here is estimated.
 */
export const GET = handle(async () => {
  const user = await requireUser();

  const since = new Date();
  since.setHours(0, 0, 0, 0);
  since.setDate(since.getDate() - (DAYS - 1));

  const [questions, answers, conversations, archived, documents, indexed, feedbackUp, feedbackDown, recent, recentMessages, lastActive] =
    await Promise.all([
      db.message.count({ where: { role: "USER", conversation: { userId: user.id } } }),
      db.message.count({ where: { role: "ASSISTANT", conversation: { userId: user.id } } }),
      db.conversation.count({ where: { userId: user.id } }),
      db.conversation.count({ where: { userId: user.id, archivedAt: { not: null } } }),
      db.document.count({ where: { userId: user.id } }),
      db.document.count({ where: { userId: user.id, processingStatus: "INDEXED" } }),
      db.messageFeedback.count({ where: { userId: user.id, rating: "UP" } }),
      db.messageFeedback.count({ where: { userId: user.id, rating: "DOWN" } }),
      db.conversation.findMany({
        where: { userId: user.id },
        select: { id: true, title: true, updatedAt: true },
        orderBy: { updatedAt: "desc" },
        take: 5,
      }),
      db.message.findMany({
        where: { role: "USER", createdAt: { gte: since }, conversation: { userId: user.id } },
        select: { createdAt: true },
      }),
      db.message.findFirst({
        where: { conversation: { userId: user.id } },
        orderBy: { createdAt: "desc" },
        select: { createdAt: true },
      }),
    ]);

  // Questions per day for the last DAYS days (server-local days).
  const perDay = new Map<string, number>();
  for (let i = 0; i < DAYS; i++) {
    const d = new Date(since);
    d.setDate(d.getDate() + i);
    perDay.set(d.toLocaleDateString("en-CA"), 0);
  }
  for (const { createdAt } of recentMessages) {
    const key = createdAt.toLocaleDateString("en-CA");
    perDay.set(key, (perDay.get(key) ?? 0) + 1);
  }

  // The RAG service caps demo guests only; registered accounts have no quota.
  let quota: Record<string, unknown> | null = null;
  try {
    quota = await rag.usage(user.id);
  } catch (error) {
    if (!(error instanceof RagError)) throw error;
  }

  return NextResponse.json({
    totals: { questions, answers, conversations, archivedConversations: archived, documents, indexedDocuments: indexed, feedbackUp, feedbackDown },
    questionsPerDay: [...perDay].map(([date, count]) => ({ date, count })),
    recentConversations: recent,
    lastActiveAt: lastActive?.createdAt ?? null,
    quota,
  });
});
