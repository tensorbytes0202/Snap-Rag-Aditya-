import { NextResponse } from "next/server";
import { handle, HttpError, parseBody, requireUser } from "@/lib/api";
import { hashPassword, verifyPassword } from "@/lib/auth";
import { db } from "@/lib/db";
import { rateLimit } from "@/lib/rate-limit";
import { createSession } from "@/lib/session";
import { changePasswordSchema } from "@/lib/validators";

export const POST = handle(async (request) => {
  const user = await requireUser();

  const limit = rateLimit(`password:${user.id}`, 5, 15 * 60);
  if (!limit.ok) throw new HttpError(429, "Too many attempts. Please wait a few minutes.");

  const { currentPassword, newPassword } = await parseBody(request, changePasswordSchema);

  const record = await db.user.findUniqueOrThrow({ where: { id: user.id } });
  if (!(await verifyPassword(currentPassword, record.passwordHash))) {
    throw new HttpError(400, "Your current password is incorrect.");
  }

  // Bumping tokenVersion signs out every other browser; this one gets a fresh cookie.
  const updated = await db.user.update({
    where: { id: user.id },
    data: { passwordHash: await hashPassword(newPassword), tokenVersion: { increment: 1 } },
    select: { id: true, tokenVersion: true },
  });
  await createSession(updated);

  return NextResponse.json({ ok: true });
});
