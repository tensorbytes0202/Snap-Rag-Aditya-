import "server-only";

import { SignJWT } from "jose";
import { env } from "@/lib/env";

/**
 * Service layer for the FastAPI RAG service. It is the only place that knows
 * the service's URLs and auth scheme; route handlers call these functions.
 *
 * Auth: the RAG service expects `Authorization: Bearer <JWT>` with
 * `sub = user id` and `type = "access"`, signed with JWT_SECRET_KEY. We mint a
 * short-lived token per call, on the server, with the signed-in user's id, so
 * the service's per-user isolation (documents, chats, memory) applies to them.
 */

export class RagError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "RagError";
  }
}

async function accessToken(userId: string): Promise<string> {
  return new SignJWT({ type: "access" })
    .setProtectedHeader({ alg: env.jwtAlgorithm })
    .setSubject(userId)
    .setExpirationTime("5m")
    .sign(env.jwtSecret);
}

/** Raw call. Returns the Response (not parsed) so callers can stream it. */
export async function ragRequest(
  userId: string,
  path: string,
  init: RequestInit & { timeoutMs?: number } = {},
): Promise<Response> {
  const { timeoutMs, headers, signal, ...rest } = init;
  const timeout = timeoutMs ? AbortSignal.timeout(timeoutMs) : undefined;

  try {
    return await fetch(env.ragServiceUrl + path, {
      ...rest,
      cache: "no-store",
      signal: signal && timeout ? AbortSignal.any([signal, timeout]) : (signal ?? timeout),
      headers: { ...(headers as Record<string, string>), Authorization: `Bearer ${await accessToken(userId)}` },
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") throw error;
    throw new RagError(503, "The AI service is not reachable. Please try again in a moment.");
  }
}

async function ragJson<T>(userId: string, path: string, init: RequestInit & { timeoutMs?: number } = {}): Promise<T> {
  const response = await ragRequest(userId, path, init);

  if (!response.ok) {
    let detail = "The AI service returned an error.";
    try {
      const body = await response.json();
      if (typeof body?.detail === "string") detail = body.detail;
    } catch {
      // keep the generic message
    }
    throw new RagError(response.status, detail);
  }

  return (await response.json()) as T;
}

// ------------------------------------------------------------------ types

export type RagDocument = { name: string; pages: number; chunks: number };

export type RagUploadResult = {
  filename: string;
  pages: number;
  total_chunks: number;
  vectors_stored: number;
};

export type RagSnapshot = {
  seq: number;
  from_turn: number;
  to_turn: number;
  state_hash: string;
  prev_hash?: string | null;
  facets: Record<string, unknown[]>;
  meta?: Record<string, unknown>;
};

export type RagCqmRecord = { turn?: number; cis?: number; headroom?: number } & Record<string, unknown>;

export type RagMemory = {
  chat_id: string;
  cqm: RagCqmRecord[];
  snapshots: RagSnapshot[];
  state: Array<Record<string, unknown>>;
  state_versions: number;
};

// -------------------------------------------------------------- endpoints

export const rag = {
  createChat: async (userId: string) => (await ragJson<{ chat_id: string }>(userId, "/chats", { method: "POST" })).chat_id,

  deleteChat: (userId: string, chatId: string) =>
    ragJson<{ deleted: string }>(userId, `/chats/${encodeURIComponent(chatId)}`, { method: "DELETE" }),

  chatMemory: (userId: string, chatId: string) => ragJson<RagMemory>(userId, `/chats/${encodeURIComponent(chatId)}/memory`),

  chatHandoff: (userId: string, chatId: string) =>
    ragJson<{ chat_id: string; handoff: string; state: Array<Record<string, unknown>> }>(
      userId,
      `/chats/${encodeURIComponent(chatId)}/handoff`,
    ),

  listDocuments: (userId: string) =>
    ragJson<{ documents: RagDocument[]; active_document: string | null }>(userId, "/documents"),

  setActiveDocument: (userId: string, name: string) =>
    ragJson<{ active_document: string }>(userId, `/documents/active/${encodeURIComponent(name)}`, { method: "POST" }),

  uploadDocument: (userId: string, file: File) => {
    const form = new FormData();
    form.append("file", file, file.name);
    // Extraction, embedding and indexing can take minutes for large PDFs.
    return ragJson<RagUploadResult>(userId, "/upload", { method: "POST", body: form, timeoutMs: 15 * 60 * 1000 });
  },

  deleteDocument: (userId: string, name: string) =>
    ragJson<{ deleted: string }>(userId, `/documents/${encodeURIComponent(name)}`, { method: "DELETE" }),

  documentFile: (userId: string, name: string) => ragRequest(userId, `/documents/${encodeURIComponent(name)}/file`),

  usage: (userId: string) => ragJson<{ guest: boolean } & Record<string, unknown>>(userId, "/auth/usage"),

  /** Opens the SSE stream of an answer. The caller reads `response.body`. */
  streamQuery: (userId: string, body: { question: string; chat_id: string }, signal?: AbortSignal) =>
    ragRequest(userId, "/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
};
