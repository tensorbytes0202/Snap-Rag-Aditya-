import { handle, requireUser } from "@/lib/api";
import { getOwnedConversation } from "@/lib/conversations";
import { db } from "@/lib/db";

type Ctx = { params: Promise<{ id: string }> };

type Citation = { document?: string; page?: number | string };

/** Downloads a conversation as Markdown (default) or JSON (?format=json). */
export const GET = handle<Ctx>(async (request, { params }) => {
  const user = await requireUser();
  const { id } = await params;
  const conversation = await getOwnedConversation(user.id, id);
  const format = new URL(request.url).searchParams.get("format") === "json" ? "json" : "md";

  const messages = await db.message.findMany({
    where: { conversationId: id },
    orderBy: [{ createdAt: "asc" }, { id: "asc" }],
  });

  const safeName = conversation.title.replace(/[^\w\- ]+/g, "").trim().slice(0, 60) || "conversation";

  if (format === "json") {
    return new Response(
      JSON.stringify({ title: conversation.title, document: conversation.documentName, messages }, null, 2),
      {
        headers: {
          "Content-Type": "application/json; charset=utf-8",
          "Content-Disposition": `attachment; filename="${safeName}.json"`,
        },
      },
    );
  }

  const lines = [`# ${conversation.title}`, ""];
  if (conversation.documentName) lines.push(`_Document: ${conversation.documentName}_`, "");

  for (const message of messages) {
    lines.push(`## ${message.role === "USER" ? "You" : "SnapRAG"}`, "", message.content, "");
    const citations = (message.metadata as { citations?: Citation[] } | null)?.citations;
    if (message.role === "ASSISTANT" && citations?.length) {
      lines.push("**Sources:** " + citations.map((c) => `${c.document} (p. ${c.page})`).join("; "), "");
    }
  }

  return new Response(lines.join("\n"), {
    headers: {
      "Content-Type": "text/markdown; charset=utf-8",
      "Content-Disposition": `attachment; filename="${safeName}.md"`,
    },
  });
});
