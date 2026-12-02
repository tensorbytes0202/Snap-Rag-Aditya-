import { NextResponse } from "next/server";
import { handle, HttpError, parseBody } from "@/lib/api";
import { DUMMY_HASH, verifyPassword } from "@/lib/auth";
import { db } from "@/lib/db";
import { clientIp, rateLimit } from "@/lib/rate-limit";
import { createSession } from "@/lib/session";
import { loginSchema } from "@/lib/validators";

export const POST = handle(async (request) => {
  const { email, password } = await parseBody(request, loginSchema);

  // Per address and per account, so one attacker can neither hammer one
  // account from many places nor many accounts from one place.
  for (const key of [`login-ip:${clientIp(request)}`, `login-email:${email}`]) {
    const limit = rateLimit(key, 10, 15 * 60);
    if (!limit.ok) {
      throw new HttpError(429, "Too many sign-in attempts. Please wait a few minutes.", {
        "Retry-After": String(limit.retryAfterSeconds),
      });
    }
  }

  const user = await db.user.findUnique({ where: { email } });
  const valid = await verifyPassword(password, user?.passwordHash ?? DUMMY_HASH);

  if (!user || !valid) throw new HttpError(401, "Incorrect email or password.");

  await createSession(user);

  return NextResponse.json({ user: { id: user.id, name: user.name, email: user.email } });
});
