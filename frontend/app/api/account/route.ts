import { NextResponse } from "next/server";
import { handle, parseBody, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { profileSchema } from "@/lib/validators";

export const GET = handle(async () => {
  const user = await requireUser();
  return NextResponse.json({ user: { id: user.id, name: user.name, email: user.email, createdAt: user.createdAt } });
});

export const PATCH = handle(async (request) => {
  const user = await requireUser();
  const { name } = await parseBody(request, profileSchema);

  const updated = await db.user.update({ where: { id: user.id }, data: { name }, select: { id: true, name: true, email: true } });

  return NextResponse.json({ user: updated });
});
