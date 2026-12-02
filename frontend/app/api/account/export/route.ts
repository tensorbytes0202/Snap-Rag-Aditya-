import { handle, requireUser } from "@/lib/api";
import { db } from "@/lib/db";

/** Everything we store for the caller, as one JSON download. */
export const GET = handle(async () => {
  const user = await requireUser();

  const [profile, settings, conversations, documents, feedback] = await Promise.all([
    db.user.findUniqueOrThrow({ where: { id: user.id }, select: { id: true, name: true, email: true, createdAt: true } }),
    db.userSettings.findUnique({ where: { userId: user.id }, select: { theme: true, preferences: true } }),
    db.conversation.findMany({
      where: { userId: user.id },
      include: { messages: { orderBy: [{ createdAt: "asc" }, { id: "asc" }] } },
      orderBy: { createdAt: "asc" },
    }),
    db.document.findMany({
      where: { userId: user.id },
      select: { filename: true, fileSize: true, pages: true, chunks: true, processingStatus: true, createdAt: true },
    }),
    db.messageFeedback.findMany({ where: { userId: user.id }, select: { messageId: true, rating: true, comment: true, createdAt: true } }),
  ]);

  const payload = { exportedAt: new Date().toISOString(), profile, settings, documents, conversations, feedback };

  return new Response(JSON.stringify(payload, null, 2), {
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Content-Disposition": 'attachment; filename="snaprag-export.json"',
      "Cache-Control": "no-store",
    },
  });
});
