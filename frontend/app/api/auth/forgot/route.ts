import { NextResponse } from "next/server";
import { handle, HttpError, parseBody } from "@/lib/api";
import { newResetToken, sha256 } from "@/lib/auth";
import { db } from "@/lib/db";
import { env } from "@/lib/env";
import { clientIp, rateLimit } from "@/lib/rate-limit";
import { forgotSchema } from "@/lib/validators";

const TOKEN_MINUTES = 30;

/**
 * Starts a password reset. The answer is always the same whether or not the
 * email has an account, so this cannot be used to find out who is registered.
 *
 * Email delivery is not configured in this project. The reset link is
 * therefore written to the server log, and -- only outside production -- also
 * returned to the page so the flow can be completed locally.
 */
export const POST = handle(async (request) => {
  const limit = rateLimit(`forgot:${clientIp(request)}`, 5, 3600);
  if (!limit.ok) {
    throw new HttpError(429, "Too many requests. Please try again later.", {
      "Retry-After": String(limit.retryAfterSeconds),
    });
  }

  const { email } = await parseBody(request, forgotSchema);
  const user = await db.user.findUnique({ where: { email }, select: { id: true } });

  let devResetLink: string | undefined;

  if (user) {
    const token = newResetToken();
    await db.passwordResetToken.create({
      data: { userId: user.id, tokenHash: sha256(token), expiresAt: new Date(Date.now() + TOKEN_MINUTES * 60_000) },
    });

    // The base URL comes from configuration, never from request headers: an
    // attacker-controlled Origin/Host would otherwise poison the link that is
    // sent to the victim. Only in development do we fall back to the request.
    const base = env.appUrl ?? (env.isProduction ? null : new URL(request.url).origin);

    if (!base) {
      console.error("APP_URL is not set; cannot create a password reset link.");
    } else if (!env.isProduction) {
      // The token is a credential: it is logged and returned only outside production.
      const link = `${base}/reset-password?token=${token}`;
      console.info(`[password reset] link for ${email} (valid ${TOKEN_MINUTES} min): ${link}`);
      devResetLink = link;
    }
  }

  return NextResponse.json({ ok: true, devResetLink });
});
