import { NextResponse } from "next/server";
import type { Prisma } from "@prisma/client";
import { handle, parseBody, requireUser } from "@/lib/api";
import { db } from "@/lib/db";
import { DEFAULT_PREFERENCES, settingsPatchSchema } from "@/lib/validators";

async function load(userId: string) {
  const row = await db.userSettings.upsert({
    where: { userId },
    create: { userId, preferences: DEFAULT_PREFERENCES },
    update: {},
  });
  return {
    theme: row.theme,
    preferences: { ...DEFAULT_PREFERENCES, ...(row.preferences as Record<string, boolean>) },
  };
}

export const GET = handle(async () => {
  const user = await requireUser();
  return NextResponse.json(await load(user.id));
});

export const PATCH = handle(async (request) => {
  const user = await requireUser();
  const patch = await parseBody(request, settingsPatchSchema);
  const current = await load(user.id);

  await db.userSettings.update({
    where: { userId: user.id },
    data: {
      ...(patch.theme ? { theme: patch.theme } : {}),
      ...(patch.preferences
        ? { preferences: { ...current.preferences, ...patch.preferences } as Prisma.InputJsonObject }
        : {}),
    },
  });

  return NextResponse.json(await load(user.id));
});
