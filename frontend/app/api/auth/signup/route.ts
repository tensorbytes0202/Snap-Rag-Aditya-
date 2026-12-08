import { NextResponse } from "next/server";
import { handle, HttpError, parseBody } from "@/lib/api";
import { hashPassword } from "@/lib/auth";
import { db } from "@/lib/db";
import { clientIp, rateLimit } from "@/lib/rate-limit";
import { createSession } from "@/lib/session";
import { DEFAULT_PREFERENCES, signupSchema } from "@/lib/validators";

export const POST = handle(async (request) => {
  const limit = rateLimit(`signup:${clientIp(request)}`, 10, 3600);
  if (!limit.ok) {
    throw new HttpError(429, "Too many sign-up attempts. Please try again later.", {
      "Retry-After": String(limit.retryAfterSeconds),
    });
  }

  const { name, email, password } = await parseBody(request, signupSchema);

  const existing = await db.user.findUnique({ where: { email }, select: { id: true } });
  if (existing) throw new HttpError(409, "An account with this email already exists.");

  const user = await db.user.create({
    data: {
      name,
      email,
      passwordHash: await hashPassword(password),
      settings: { create: { preferences: DEFAULT_PREFERENCES } },
    },
    select: { id: true, name: true, email: true, tokenVersion: true },
  });

  await createSession(user);

  return NextResponse.json({ user: { id: user.id, name: user.name, email: user.email } }, { status: 201 });
});
