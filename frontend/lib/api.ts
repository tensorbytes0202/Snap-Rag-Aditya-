import "server-only";

import { NextResponse } from "next/server";
import { ZodError, type ZodType } from "zod";
import { getSessionUser, type SessionUser } from "@/lib/session";
import { RagError } from "@/services/rag";

export class HttpError extends Error {
  constructor(
    public status: number,
    message: string,
    public headers?: Record<string, string>,
  ) {
    super(message);
  }
}

export const jsonError = (status: number, message: string, headers?: Record<string, string>) =>
  NextResponse.json({ error: message }, { status, headers });

/** The signed-in user or a 401. */
export async function requireUser(): Promise<SessionUser> {
  const user = await getSessionUser();
  if (!user) throw new HttpError(401, "You need to sign in.");
  return user;
}

/** Parses a JSON body with a zod schema (400 with a readable message on failure). */
export async function parseBody<T>(request: Request, schema: ZodType<T>): Promise<T> {
  let raw: unknown;
  try {
    raw = await request.json();
  } catch {
    throw new HttpError(400, "The request body is not valid JSON.");
  }
  return schema.parse(raw);
}

type Handler<C> = (request: Request, context: C) => Promise<Response>;

/**
 * Wraps a route handler so thrown errors become clean JSON responses: no stack
 * traces or internals reach the browser.
 */
export function handle<C = unknown>(handler: Handler<C>): Handler<C> {
  return async (request, context) => {
    try {
      return await handler(request, context);
    } catch (error) {
      if (error instanceof HttpError) return jsonError(error.status, error.message, error.headers);
      if (error instanceof ZodError) {
        return jsonError(400, error.issues[0]?.message ?? "Invalid input.");
      }
      if (error instanceof RagError) {
        // Pass the service's status through for the cases the UI handles
        // (quota 429, conflicts 409, validation 4xx); hide everything else.
        const status = error.status >= 400 && error.status < 500 ? error.status : 502;
        return jsonError(status, error.message);
      }
      console.error("Unhandled API error:", error);
      return jsonError(500, "Something went wrong. Please try again.");
    }
  };
}
