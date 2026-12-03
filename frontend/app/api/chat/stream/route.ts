import type { Prisma } from "@prisma/client";
import { handle, HttpError, parseBody, requireUser } from "@/lib/api";
import { conversationTitle, getOwnedConversation } from "@/lib/conversations";
import { db } from "@/lib/db";
import { rateLimit } from "@/lib/rate-limit";
import { chatStreamSchema } from "@/lib/validators";
import { rag, RagError } from "@/services/rag";

// The stream outlives the default function timeout for long answers.
export const maxDuration = 300;
export const dynamic = "force-dynamic";

type StreamEvent = { type: string } & Record<string, unknown>;

// An SSE frame ends with a blank line; fields inside it are one per line.
const SSE_FRAME_END = String.fromCharCode(10, 10);
const SSE_LINE_END = String.fromCharCode(10);

/**
 * Answers a question about a document and streams the answer as Server-Sent
 * Events.
 *
 * The RAG service's events (`step`, `token`, `citations`, `verification`,
 * `revised`, `error`) are forwarded unchanged. This route adds `init` (ids,
 * first), `saved` (database ids of the stored messages, last) and ends with
 * `done`. The finished turn -- including a partial one if the reader stopped --
 * is stored in PostgreSQL; the service keeps its own turn log for memory.
 */
export const POST = handle(async (request) => {
  const user = await requireUser();

  const limit = rateLimit(`chat:${user.id}`, 30, 60);
  if (!limit.ok) {
    throw new HttpError(429, "You are sending messages too quickly. Please wait a moment.", {
      "Retry-After": String(limit.retryAfterSeconds),
    });
  }

  const body = await parseBody(request, chatStreamSchema);

  let conversation = body.conversationId ? await getOwnedConversation(user.id, body.conversationId) : null;

  // ---- what to ask, and which stored messages it replaces
  let question = body.content?.trim() ?? "";
  let staleFrom: Date | null = null; // messages created at/after this are replaced
  let reuseLastUserMessage = false;

  if (body.regenerate || body.editMessageId) {
    if (!conversation) throw new HttpError(400, "There is no conversation to change.");

    if (body.editMessageId) {
      const target = await db.message.findFirst({
        where: { id: body.editMessageId, conversationId: conversation.id, role: "USER" },
      });
      if (!target) throw new HttpError(404, "Message not found.");
      staleFrom = target.createdAt;
    } else {
      const last = await db.message.findFirst({
        where: { conversationId: conversation.id, role: "USER" },
        orderBy: [{ createdAt: "desc" }, { id: "desc" }],
      });
      if (!last) throw new HttpError(400, "There is nothing to regenerate.");
      question = last.content;
      staleFrom = new Date(last.createdAt.getTime() + 1); // keep the question, drop what followed
      reuseLastUserMessage = true;
    }
  }

  if (!question) throw new HttpError(400, "Type a question first.");

  // ---- the document to ask about. It must be one of the caller's own indexed
  // documents: the RAG service searches the whole collection when no document
  // is active, so we never let a request through without one.
  const documentName = body.documentName ?? conversation?.documentName ?? undefined;
  if (!documentName) throw new HttpError(400, "Select a document to ask about. Upload one in the Library first.");

  const document = await db.document.findFirst({
    where: { userId: user.id, filename: documentName, processingStatus: "INDEXED" },
    select: { filename: true },
  });
  if (!document) throw new HttpError(400, "That document is not available. Pick one of your indexed documents.");

  // ---- conversation + RAG-service chat
  if (!conversation) {
    conversation = await db.conversation.create({
      data: { userId: user.id, title: conversationTitle(question), documentName },
    });
  } else if (conversation.documentName !== documentName) {
    conversation = await db.conversation.update({ where: { id: conversation.id }, data: { documentName } });
  }

  let chatId = conversation.backendChatId;
  if (!chatId) {
    chatId = await rag.createChat(user.id);
    conversation = await db.conversation.update({ where: { id: conversation.id }, data: { backendChatId: chatId } });
  }

  await rag.setActiveDocument(user.id, documentName);

  // ---- open the answer stream before touching stored messages, so a failure
  // here (quota, outage) leaves the history exactly as it was
  const upstream = await rag.streamQuery(user.id, { question, chat_id: chatId }, request.signal);

  if (!upstream.ok || !upstream.body) {
    let detail = "The AI service could not answer right now.";
    try {
      const payload = await upstream.json();
      if (typeof payload?.detail === "string") detail = payload.detail;
    } catch {
      // keep the generic message
    }
    throw new RagError(upstream.status, detail);
  }

  if (staleFrom) {
    await db.message.deleteMany({ where: { conversationId: conversation.id, createdAt: { gte: staleFrom } } });
  }

  const userMessage = reuseLastUserMessage
    ? await db.message.findFirst({
        where: { conversationId: conversation.id, role: "USER" },
        orderBy: [{ createdAt: "desc" }, { id: "desc" }],
      })
    : await db.message.create({ data: { conversationId: conversation.id, role: "USER", content: question } });

  const conversationId = conversation.id;
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  const reader = upstream.body.getReader();
  let clientGone = false;

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: StreamEvent) => {
        try {
          controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
        } catch {
          // The reader went away; we still finish and store the answer.
        }
      };

      send({ type: "init", conversationId, userMessageId: userMessage?.id ?? null, documentName });

      const state = {
        tokens: [] as string[],
        steps: [] as Array<{ message: string; detail?: unknown }>,
        citations: [] as unknown[],
        sources: [] as unknown[],
        verification: null as Record<string, unknown> | null,
        confidence: null as number | null,
        signals: null as unknown,
        attempts: null as unknown,
        revisedAnswer: null as string | null,
        failure: null as string | null,
        stopped: false,
      };

      const apply = (event: StreamEvent) => {
        switch (event.type) {
          case "step":
            state.steps.push({ message: String(event.message), detail: event.detail });
            break;
          case "token":
            state.tokens.push(String(event.token ?? ""));
            break;
          case "citations":
            state.citations = (event.citations as unknown[]) ?? [];
            state.sources = (event.sources as unknown[]) ?? [];
            break;
          case "verification":
            state.verification = {
              supported: event.supported,
              complete: event.complete,
              missingParts: event.missing_parts,
              details: event.verification,
            };
            state.confidence = typeof event.confidence === "number" ? event.confidence : null;
            state.signals = event.signals ?? null;
            break;
          case "revised":
            state.revisedAnswer = String(event.answer ?? "");
            state.citations = (event.citations as unknown[]) ?? state.citations;
            state.sources = (event.sources as unknown[]) ?? state.sources;
            state.verification = {
              supported: event.supported,
              complete: event.complete,
              missingParts: event.missing_parts,
            };
            state.confidence = typeof event.confidence === "number" ? event.confidence : state.confidence;
            state.signals = event.signals ?? state.signals;
            state.attempts = event.attempts ?? null;
            break;
          case "error":
            state.failure = String(event.message ?? "The AI service reported an error.");
            break;
        }
      };

      try {
        let buffer = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split(SSE_FRAME_END);
          buffer = frames.pop() ?? "";

          for (const frame of frames) {
            const line = frame.split(SSE_LINE_END).find((l) => l.startsWith("data: "));
            if (!line) continue;

            let event: StreamEvent;
            try {
              event = JSON.parse(line.slice(6));
            } catch {
              continue;
            }

            if (event.type === "done") continue; // we send our own after saving
            apply(event);
            send(event);
          }
        }
        if (clientGone) state.stopped = true;
      } catch (error) {
        if (clientGone || request.signal.aborted || (error instanceof Error && error.name === "AbortError")) {
          state.stopped = true;
        } else {
          console.error("Answer stream failed:", error);
          state.failure = "The connection to the AI service was interrupted.";
          send({ type: "error", message: state.failure });
        }
      }

      // ---- store what we have (a partial answer too if the reader stopped)
      let assistantId: string | null = null;
      const content = state.revisedAnswer ?? state.tokens.join("");

      try {
        if (content.trim()) {
          const metadata = {
            citations: state.citations,
            sources: state.sources,
            verification: state.verification,
            confidence: state.confidence,
            signals: state.signals,
            attempts: state.attempts,
            steps: state.steps,
            revised: state.revisedAnswer !== null,
            stopped: state.stopped,
            documentName,
          } as Prisma.InputJsonObject;
          const message = await db.message.create({
            data: { conversationId, role: "ASSISTANT", content, metadata },
            select: { id: true },
          });
          assistantId = message.id;
        }
        await db.conversation.update({ where: { id: conversationId }, data: { updatedAt: new Date() } });
      } catch (error) {
        console.error("Could not store the answer:", error);
      }

      send({ type: "saved", assistantMessageId: assistantId, userMessageId: userMessage?.id ?? null, stopped: state.stopped });
      send({ type: "done" });

      try {
        controller.close();
      } catch {
        // already closed by the reader
      }
    },
    cancel() {
      // Browser disconnected or pressed stop: request.signal aborts the
      // upstream read, and start() stores the partial answer.
      clientGone = true;
      reader.cancel().catch(() => {});
    },
  });

  return new Response(stream, {
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
    },
  });
});
