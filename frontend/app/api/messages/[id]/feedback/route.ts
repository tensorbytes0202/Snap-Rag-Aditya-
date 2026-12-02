import { NextResponse } from "next/server";
import { handle, HttpError, parseBody, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { feedbackSchema } from "@/lib/validators";

type Ctx = { params: Promise<{ id: string }> };

/** Thumbs up/down on an answer. `rating: null` removes the caller's feedback. */
export const PUT = handle<Ctx>(async (request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const { rating, comment } = await parseBody(request, feedbackSchema);

  // Only answers in the caller's own conversations can be rated.
  const message = await db.message.findFirst({
    where: { id, role: "ASSISTANT", conversation: { userId: user.id } },
    select: { id: true },
  });
  if (!message) throw new HttpError(404, "Message not found.");

  if (rating === null) {
    await db.messageFeedback.deleteMany({ where: { messageId: id, userId: user.id } });
    return NextResponse.json({ feedback: null });
  }

  await db.messageFeedback.upsert({
    where: { messageId_userId: { messageId: id, userId: user.id } },
    create: { messageId: id, userId: user.id, rating, comment },
    update: { rating, comment },
  });

  return NextResponse.json({ feedback: rating });
});
