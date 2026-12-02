import { handle, HttpError, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { rag } from "@/services/rag";

type Ctx = { params: Promise<{ id: string }> };

/** The stored PDF, streamed through for the in-app preview (owner only). */
export const GET = handle<Ctx>(async (_request, { params }) => {
  const user = await requireUser();
  const { id } = await params;

  const document = await db.document.findFirst({ where: { id, userId: user.id, processingStatus: "INDEXED" } });
  if (!document) throw new HttpError(404, "Document not found.");

  const upstream = await rag.documentFile(user.id, document.filename);
  if (!upstream.ok || !upstream.body) throw new HttpError(404, "The file is not available.");

  return new Response(upstream.body, {
    headers: {
      "Content-Type": "application/pdf",
      "Content-Disposition": `inline; filename="${encodeURIComponent(document.filename)}"`,
      "Cache-Control": "private, no-store",
      "X-Content-Type-Options": "nosniff",
    },
  });
});
