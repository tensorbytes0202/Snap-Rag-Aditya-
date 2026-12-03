// Browser-side calls to our own Next.js API routes. Nothing here talks to the
// RAG service or sees a secret: the routes do that on the server.

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

export async function api<T = unknown>(url: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, headers, ...rest } = init;

  let response: Response;
  try {
    response = await fetch(url, {
      ...rest,
      headers: { ...(json !== undefined ? { "Content-Type": "application/json" } : {}), ...headers },
      body: json !== undefined ? JSON.stringify(json) : rest.body,
    });
  } catch {
    throw new ApiError(0, "Cannot reach the server. Check your connection.");
  }

  if (response.status === 401 && typeof window !== "undefined" && !url.startsWith("/api/auth/")) {
    window.location.href = "/login?next=" + encodeURIComponent(window.location.pathname);
    throw new ApiError(401, "Your session has ended. Please sign in again.");
  }

  const text = await response.text();
  let body: unknown = null;
  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    // non-JSON body
  }

  if (!response.ok) {
    const message = (body as { error?: string } | null)?.error ?? "Something went wrong. Please try again.";
    throw new ApiError(response.status, message);
  }

  return body as T;
}

// ------------------------------------------------------------- shared types

export type ConversationSummary = {
  id: string;
  title: string;
  documentName: string | null;
  createdAt: string;
  updatedAt: string;
  archivedAt: string | null;
  messageCount?: number;
};

export type Source = {
  document: string | null;
  page: number | string | null;
  text: string;
  vector_score?: number | null;
  bm25_score?: number | null;
  rerank_score?: number | null;
  retrieval_type?: string | null;
};

export type Citation = { source_id?: number; document: string; page: number | string };

export type AnswerMetadata = {
  citations?: Citation[];
  sources?: Source[];
  verification?: {
    supported?: boolean | null;
    complete?: boolean | null;
    missingParts?: string[];
  } | null;
  confidence?: number | null;
  steps?: Array<{ message: string; detail?: unknown }>;
  revised?: boolean;
  stopped?: boolean;
  documentName?: string;
};

export type ChatMessage = {
  id: string;
  role: "USER" | "ASSISTANT";
  content: string;
  createdAt?: string;
  metadata?: AnswerMetadata | null;
  feedback?: "UP" | "DOWN" | null;
  streaming?: boolean;
  error?: string;
};

export type DocumentItem = {
  id: string;
  filename: string;
  fileSize: number;
  mimeType: string;
  pages: number | null;
  chunks: number | null;
  processingStatus: "PROCESSING" | "INDEXED" | "FAILED";
  errorMessage: string | null;
  createdAt: string;
};

export type StreamEvent = { type: string } & Record<string, unknown>;

/**
 * POSTs to the chat stream route and calls `onEvent` for each server-sent
 * event until the stream ends. Resolves when finished; rejects with ApiError
 * if the request itself fails (quota, validation, outage). Aborting `signal`
 * stops the answer (the server keeps what was generated).
 */
export async function streamChat(
  body: Record<string, unknown>,
  onEvent: (event: StreamEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  let response: Response;
  try {
    response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (error) {
    if ((error as Error).name === "AbortError") return;
    throw new ApiError(0, "Cannot reach the server. Check your connection.");
  }

  if (response.status === 401) {
    window.location.href = "/login?next=" + encodeURIComponent(window.location.pathname);
    return;
  }

  if (!response.ok || !response.body) {
    let message = "The answer could not be started.";
    try {
      message = (await response.json()).error ?? message;
    } catch {
      // keep default
    }
    throw new ApiError(response.status, message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const frameEnd = String.fromCharCode(10, 10);
  let buffer = "";

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split(frameEnd);
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        const line = frame.split(String.fromCharCode(10)).find((l) => l.startsWith("data: "));
        if (!line) continue;
        try {
          onEvent(JSON.parse(line.slice(6)));
        } catch {
          // ignore a malformed frame
        }
      }
    }
  } catch (error) {
    if ((error as Error).name !== "AbortError") throw new ApiError(0, "The connection was interrupted.");
  }
}
