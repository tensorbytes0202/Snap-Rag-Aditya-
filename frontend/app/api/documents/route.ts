import { NextResponse } from "next/server";
import { handle, HttpError, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { rateLimit } from "@/lib/rate-limit";
import { rag, RagError } from "@/services/rag";

// Vercel Hobby caps functions at 300 s.
export const maxDuration = 300;
export const dynamic = "force-dynamic";

const MAX_BYTES = 50 * 1024 * 1024; // same cap as the RAG service
const STALE_PROCESSING_MS = 20 * 60 * 1000;

/**
 * The caller's documents. Each call reconciles our records with the RAG
 * service's registry, which is what actually answers questions: page/chunk
 * counts come from there, an uploaded file that never finished is marked
 * failed, and an "indexed" one the service no longer has is marked failed too.
 */
export const GET = handle(async (request) => {
  const user = await requireUser();
  const q = new URL(request.url).searchParams.get("q")?.trim().slice(0, 100);

  let registry: Map<string, { pages: number; chunks: number }> | null = null;
  try {
    const { documents } = await rag.listDocuments(user.id);
    registry = new Map(documents.map((d) => [d.name, { pages: d.pages, chunks: d.chunks }]));
  } catch (error) {
    if (!(error instanceof RagError)) throw error;
  }

  const rows = await db.document.findMany({ where: { userId: user.id }, orderBy: { createdAt: "desc" } });

  if (registry) {
    const now = Date.now();
    await Promise.all(
      rows.flatMap((row) => {
        const live = registry.get(row.filename);

        if (row.processingStatus === "INDEXED" && !live) {
          row.processingStatus = "FAILED";
          row.errorMessage = "This document is no longer in the search index. Upload it again.";
          return [db.document.update({ where: { id: row.id }, data: { processingStatus: "FAILED", errorMessage: row.errorMessage } })];
        }

        if (row.processingStatus === "PROCESSING" && live) {
          Object.assign(row, { processingStatus: "INDEXED", pages: live.pages, chunks: live.chunks });
          return [db.document.update({ where: { id: row.id }, data: { processingStatus: "INDEXED", pages: live.pages, chunks: live.chunks } })];
        }

        if (row.processingStatus === "PROCESSING" && now - row.createdAt.getTime() > STALE_PROCESSING_MS) {
          row.processingStatus = "FAILED";
          row.errorMessage = "Processing did not finish. Upload the file again.";
          return [db.document.update({ where: { id: row.id }, data: { processingStatus: "FAILED", errorMessage: row.errorMessage } })];
        }

        return [];
      }),
    );
  }

  const visible = q ? rows.filter((r) => r.filename.toLowerCase().includes(q.toLowerCase())) : rows;

  return NextResponse.json({
    serviceAvailable: registry !== null,
    documents: visible.map((d) => ({
      id: d.id,
      filename: d.filename,
      fileSize: d.fileSize,
      mimeType: d.mimeType,
      pages: d.pages,
      chunks: d.chunks,
      processingStatus: d.processingStatus,
      errorMessage: d.errorMessage,
      createdAt: d.createdAt,
    })),
  });
});

/** Uploads a PDF and indexes it (extract -> chunk -> embed -> Qdrant + BM25). */
export const POST = handle(async (request) => {
  const user = await requireUser();

  const limit = rateLimit(`upload:${user.id}`, 20, 3600);
  if (!limit.ok) throw new HttpError(429, "Too many uploads. Please try again later.");

  const form = await request.formData().catch(() => null);
  const file = form?.get("file");

  if (!(file instanceof File)) throw new HttpError(400, "Choose a PDF file to upload.");
  if (!file.name.toLowerCase().endsWith(".pdf") || (file.type && file.type !== "application/pdf")) {
    throw new HttpError(400, "Only PDF files are supported.");
  }
  if (file.size === 0) throw new HttpError(400, "That file is empty.");
  if (file.size > MAX_BYTES) throw new HttpError(413, `The file is too large. The limit is ${MAX_BYTES / 1024 / 1024} MB.`);

  // The service verifies the %PDF header and sanitises the name; we only need
  // a key to track the upload under until it answers with the stored name.
  const provisional = file.name.replace(/\\/g, "/").split("/").pop()!.trim();

  const record = await db.document.upsert({
    where: { userId_filename: { userId: user.id, filename: provisional } },
    create: { userId: user.id, filename: provisional, fileSize: file.size, mimeType: "application/pdf", processingStatus: "PROCESSING" },
    update: { fileSize: file.size, processingStatus: "PROCESSING", errorMessage: null, createdAt: new Date() },
  });

  try {
    const result = await rag.uploadDocument(user.id, file);

    const updated = await db.document.update({
      where: { id: record.id },
      data: {
        filename: result.filename,
        pages: result.pages,
        chunks: result.total_chunks,
        processingStatus: "INDEXED",
        errorMessage: null,
      },
    });

    return NextResponse.json({ document: { id: updated.id, filename: updated.filename, pages: updated.pages, chunks: updated.chunks } }, { status: 201 });
  } catch (error) {
    const message = error instanceof RagError ? error.message : "The document could not be processed.";
    await db.document.update({ where: { id: record.id }, data: { processingStatus: "FAILED", errorMessage: message } });
    throw error;
  }
});
