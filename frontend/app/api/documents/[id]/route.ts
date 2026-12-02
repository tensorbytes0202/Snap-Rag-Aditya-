import { NextResponse } from "next/server";
import { handle, HttpError, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { rag, RagError } from "@/services/rag";

type Ctx = { params: Promise<{ id: string }> };

async function ownedDocument(userId: string, id: string) {
  const document = await db.document.findFirst({ where: { id, userId } });
  if (!document) throw new HttpError(404, "Document not found.");
  return document;
}

export const DELETE = handle<Ctx>(async (_request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const document = await ownedDocument(user.id, id);

  // Vectors, BM25 index and stored PDF live in the RAG service.
  try {
    await rag.deleteDocument(user.id, document.filename);
  } catch (error) {
    // Already gone there (or never finished indexing) is fine; an outage is not,
    // or the vectors would stay behind with no record pointing at them.
    if (!(error instanceof RagError && error.status === 404)) throw error;
  }

  await db.$transaction([
    db.conversation.updateMany({ where: { userId: user.id, documentName: document.filename }, data: { documentName: null } }),
    db.document.delete({ where: { id } }),
  ]);

  return NextResponse.json({ deleted: id });
});
