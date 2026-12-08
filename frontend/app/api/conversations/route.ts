import { NextResponse } from "next/server";
import { Prisma } from "@prisma/client";
import { handle, requireUser } from "@/lib/api";
import { conversationSelect } from "@/lib/conversations";
import { db } from "@/lib/db";

/**
 * The signed-in user's conversations, most recently active first.
 *   ?q=        match in the title or in any message
 *   ?archived= "true" lists archived chats, otherwise active ones
 *   ?cursor=   id of the last row of the previous page; ?limit= (default 30)
 */
export const GET = handle(async (request) => {
  const user = await requireUser();
  const params = new URL(request.url).searchParams;

  const q = params.get("q")?.trim().slice(0, 100);
  const archived = params.get("archived") === "true";
  const cursor = params.get("cursor") || undefined;
  const limit = Math.min(Math.max(Number(params.get("limit")) || 30, 1), 100);

  let matchingIds: string[] | undefined;
  if (q) {
    const archivedFilter = archived
      ? Prisma.sql`c.\`archivedAt\` IS NOT NULL`
      : Prisma.sql`c.\`archivedAt\` IS NULL`;
    const matches = await db.$queryRaw<{ id: string }[]>(Prisma.sql`
      SELECT c.\`id\`
      FROM \`Conversation\` AS c
      WHERE c.\`userId\` = ${user.id}
        AND ${archivedFilter}
        AND (
          LOCATE(LOWER(${q}), LOWER(c.\`title\`)) > 0
          OR EXISTS (
            SELECT 1
            FROM \`Message\` AS m
            WHERE m.\`conversationId\` = c.\`id\`
              AND LOCATE(LOWER(${q}), LOWER(m.\`content\`)) > 0
          )
        )
    `);
    matchingIds = matches.map(({ id }) => id);
  }

  const where: Prisma.ConversationWhereInput = {
    userId: user.id,
    archivedAt: archived ? { not: null } : null,
    ...(matchingIds ? { id: { in: matchingIds } } : {}),
  };

  const rows = await db.conversation.findMany({
    where,
    select: { ...conversationSelect, _count: { select: { messages: true } } },
    orderBy: [{ updatedAt: "desc" }, { id: "desc" }],
    take: limit + 1,
    ...(cursor ? { cursor: { id: cursor }, skip: 1 } : {}),
  });

  const hasMore = rows.length > limit;
  const page = hasMore ? rows.slice(0, limit) : rows;

  return NextResponse.json({
    conversations: page.map(({ _count, ...c }) => ({ ...c, messageCount: _count.messages })),
    nextCursor: hasMore ? page[page.length - 1].id : null,
  });
});
