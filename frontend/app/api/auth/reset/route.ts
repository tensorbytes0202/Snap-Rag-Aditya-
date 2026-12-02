import { NextResponse } from "next/server";
import { handle, HttpError, parseBody } from "@/lib/api";
import { hashPassword, sha256 } from "@/lib/auth";
import { db } from "@/lib/db";
import { clientIp, rateLimit } from "@/lib/rate-limit";
import { resetSchema } from "@/lib/validators";

export const POST = handle(async (request) => {
  const limit = rateLimit(`reset:${clientIp(request)}`, 10, 3600);
  if (!limit.ok) throw new HttpError(429, "Too many attempts. Please try again later.");

  const { token, password } = await parseBody(request, resetSchema);

  const record = await db.passwordResetToken.findUnique({ where: { tokenHash: sha256(token) } });
  if (!record || record.usedAt || record.expiresAt < new Date()) {
    throw new HttpError(400, "This reset link is invalid or has expired. Request a new one.");
  }

  // New hash, bumped tokenVersion (signs out every existing session), and the
  // token is spent -- all or nothing.
  await db.$transaction([
    db.user.update({
      where: { id: record.userId },
      data: { passwordHash: await hashPassword(password), tokenVersion: { increment: 1 } },
    }),
    db.passwordResetToken.updateMany({ where: { userId: record.userId, usedAt: null }, data: { usedAt: new Date() } }),
  ]);

  return NextResponse.json({ ok: true });
});
