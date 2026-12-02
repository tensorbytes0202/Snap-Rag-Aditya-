import { redirect } from "next/navigation";
import { AppProviders } from "@/components/app/app-context";
import { AppShell } from "@/components/app/app-shell";
import { db } from "@/lib/db";
import { getSessionUser } from "@/lib/session";
import { DEFAULT_PREFERENCES } from "@/lib/validators";

export default async function DashboardLayout({ children }: { children: React.ReactNode }) {
  // The real authorization check (the proxy only looks for a cookie).
  const user = await getSessionUser();
  if (!user) redirect("/login");

  const settings = await db.userSettings.findUnique({ where: { userId: user.id } });

  return (
    <AppProviders
      user={{ id: user.id, name: user.name, email: user.email }}
      preferences={{ ...DEFAULT_PREFERENCES, ...((settings?.preferences as Record<string, boolean> | null) ?? {}) }}
      theme={settings?.theme ?? "system"}
    >
      <AppShell>{children}</AppShell>
    </AppProviders>
  );
}
