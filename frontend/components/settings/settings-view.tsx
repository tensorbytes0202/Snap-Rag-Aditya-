"use client";

import { Download, Loader2, Monitor, Moon, Sun, Trash2 } from "lucide-react";
import { useTheme } from "next-themes";
import { useState } from "react";
import { toast } from "sonner";
import { notifyConversationsChanged, useUser } from "@/components/app/app-context";
import { ConfirmDialog } from "@/components/app/conversation-dialogs";
import { PageHeader } from "@/components/page-header";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatDate } from "@/lib/format";
import { useMounted } from "@/hooks/use-mounted";
import { cn } from "@/lib/utils";
import { changePasswordSchema, profileSchema } from "@/lib/validators";
import { api, ApiError } from "@/services/api-client";

function Section({ title, description, children }: { title: string; description?: string; children: React.ReactNode }) {
  return (
    <section className="rounded-2xl border bg-card">
      <div className="border-b px-5 py-4">
        <h2 className="font-medium">{title}</h2>
        {description ? <p className="mt-0.5 text-sm text-muted-foreground">{description}</p> : null}
      </div>
      <div className="divide-y">{children}</div>
    </section>
  );
}

function Row({ label, description, children, htmlFor }: { label: string; description?: string; children: React.ReactNode; htmlFor?: string }) {
  return (
    <div className="flex flex-col gap-3 px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        <Label htmlFor={htmlFor} className="text-sm font-medium">
          {label}
        </Label>
        {description ? <p className="mt-0.5 text-sm text-muted-foreground">{description}</p> : null}
      </div>
      <div className="shrink-0">{children}</div>
    </div>
  );
}

export function SettingsView({ memberSince }: { memberSince: string }) {
  const { user, setUserName, preferences, updatePreferences } = useUser();
  const { theme, setTheme } = useTheme();
  const mounted = useMounted();

  // ---- account
  const [name, setName] = useState(user.name);
  const [savingName, setSavingName] = useState(false);

  async function saveName(event: React.FormEvent) {
    event.preventDefault();
    const parsed = profileSchema.safeParse({ name });
    if (!parsed.success) return toast.error(parsed.error.issues[0].message);
    setSavingName(true);
    try {
      await api("/api/account", { method: "PATCH", json: parsed.data });
      setUserName(parsed.data.name);
      toast.success("Profile updated");
    } catch (e) {
      toast.error(e instanceof ApiError ? e.message : "Could not update your profile.");
    } finally {
      setSavingName(false);
    }
  }

  // ---- security
  const [pw, setPw] = useState({ current: "", next: "", confirm: "" });
  const [pwError, setPwError] = useState("");
  const [savingPw, setSavingPw] = useState(false);

  async function changePassword(event: React.FormEvent) {
    event.preventDefault();
    if (pw.next !== pw.confirm) return setPwError("The new passwords do not match.");
    const parsed = changePasswordSchema.safeParse({ currentPassword: pw.current, newPassword: pw.next });
    if (!parsed.success) return setPwError(parsed.error.issues[0].message);
    setPwError("");
    setSavingPw(true);
    try {
      await api("/api/account/password", { method: "POST", json: parsed.data });
      setPw({ current: "", next: "", confirm: "" });
      toast.success("Password changed. Other devices have been signed out.");
    } catch (e) {
      setPwError(e instanceof ApiError ? e.message : "Could not change the password.");
    } finally {
      setSavingPw(false);
    }
  }

  // ---- data
  const [confirmClear, setConfirmClear] = useState(false);

  const themes = [
    { id: "light", label: "Light", icon: Sun },
    { id: "dark", label: "Dark", icon: Moon },
    { id: "system", label: "System", icon: Monitor },
  ] as const;

  function chooseTheme(id: "light" | "dark" | "system") {
    setTheme(id);
    api("/api/settings", { method: "PATCH", json: { theme: id } }).catch(() => toast.error("Could not save your theme."));
  }

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-3xl space-y-6 px-4 py-8 sm:px-6">
        <PageHeader title="Settings" description="Manage how SnapRAG looks and behaves, and your account and data." />

        <Tabs defaultValue="general">
          <TabsList className="h-auto w-full flex-wrap justify-start">
            <TabsTrigger value="general">General</TabsTrigger>
            <TabsTrigger value="appearance">Appearance</TabsTrigger>
            <TabsTrigger value="account">Account</TabsTrigger>
            <TabsTrigger value="security">Security</TabsTrigger>
            <TabsTrigger value="ai">AI preferences</TabsTrigger>
            <TabsTrigger value="data">Data</TabsTrigger>
          </TabsList>

          <TabsContent value="general" className="mt-6 space-y-6">
            <Section title="Chat" description="How the message box behaves.">
              <Row label="Send with Enter" description="Off: Enter adds a new line and Ctrl+Enter sends." htmlFor="send-enter">
                <Switch id="send-enter" checked={preferences.sendOnEnter} onCheckedChange={(v) => void updatePreferences({ sendOnEnter: v })} />
              </Row>
              <Row label="Show progress steps" description="Shows what SnapRAG is doing while it answers (retrieving, verifying…)." htmlFor="show-steps">
                <Switch id="show-steps" checked={preferences.showSteps} onCheckedChange={(v) => void updatePreferences({ showSteps: v })} />
              </Row>
            </Section>
            <Section title="Keyboard shortcuts">
              {[
                ["Send message", preferences.sendOnEnter ? "Enter" : "Ctrl + Enter"],
                ["New line", preferences.sendOnEnter ? "Shift + Enter" : "Enter"],
                ["Stop generating", "Esc"],
                ["Focus the message box", "/"],
                ["New chat", "Ctrl + Shift + O"],
              ].map(([label, keys]) => (
                <Row key={label} label={label}>
                  <kbd className="rounded-md border bg-muted px-2 py-1 font-mono text-xs">{keys}</kbd>
                </Row>
              ))}
            </Section>
          </TabsContent>

          <TabsContent value="appearance" className="mt-6">
            <Section title="Theme" description="Saved to your account, so it follows you across devices.">
              <div className="grid grid-cols-3 gap-3 p-5" role="radiogroup" aria-label="Theme">
                {themes.map(({ id, label, icon: Icon }) => {
                  const active = mounted && theme === id;
                  return (
                    <button
                      key={id}
                      role="radio"
                      aria-checked={active}
                      onClick={() => chooseTheme(id)}
                      className={cn("flex flex-col items-center gap-2 rounded-xl border p-4 text-sm transition-colors hover:bg-muted", active && "border-primary bg-primary/5 font-medium")}
                    >
                      <Icon className="size-5" /> {label}
                    </button>
                  );
                })}
              </div>
            </Section>
          </TabsContent>

          <TabsContent value="account" className="mt-6">
            <Section title="Profile">
              <form method="post" onSubmit={saveName} className="space-y-4 p-5">
                <div className="space-y-1.5">
                  <Label htmlFor="name">Name</Label>
                  <Input id="name" value={name} onChange={(e) => setName(e.target.value)} maxLength={80} className="h-9 max-w-sm" />
                </div>
                <div className="space-y-1.5">
                  <Label htmlFor="email">Email</Label>
                  <Input id="email" value={user.email} readOnly className="h-9 max-w-sm bg-muted/50" />
                  <p className="text-xs text-muted-foreground">Member since {formatDate(memberSince)}. Your email cannot be changed here.</p>
                </div>
                <Button type="submit" disabled={savingName || name.trim() === user.name || !name.trim()}>
                  {savingName ? <Loader2 className="animate-spin" /> : null} Save changes
                </Button>
              </form>
            </Section>
          </TabsContent>

          <TabsContent value="security" className="mt-6">
            <Section title="Change password" description="Changing it signs you out on every other device.">
              <form method="post" onSubmit={changePassword} className="space-y-4 p-5">
                {(
                  [
                    ["current", "Current password", "current-password"],
                    ["next", "New password", "new-password"],
                    ["confirm", "Confirm new password", "new-password"],
                  ] as const
                ).map(([key, label, autoComplete]) => (
                  <div key={key} className="space-y-1.5">
                    <Label htmlFor={`pw-${key}`}>{label}</Label>
                    <Input id={`pw-${key}`} type="password" autoComplete={autoComplete} value={pw[key]} onChange={(e) => setPw((p) => ({ ...p, [key]: e.target.value }))} className="h-9 max-w-sm" />
                  </div>
                ))}
                <p className="text-xs text-muted-foreground">At least 8 characters, with letters and a number.</p>
                {pwError ? (
                  <p role="alert" className="text-sm text-destructive">
                    {pwError}
                  </p>
                ) : null}
                <Button type="submit" disabled={savingPw || !pw.current || !pw.next}>
                  {savingPw ? <Loader2 className="animate-spin" /> : null} Update password
                </Button>
              </form>
            </Section>
          </TabsContent>

          <TabsContent value="ai" className="mt-6">
            <Section title="Answer display" description="Choose what is shown with each answer. Retrieval and verification always run in the background.">
              <Row label="Show source citations" description="The pages an answer relies on, and the retrieved passages." htmlFor="show-sources">
                <Switch id="show-sources" checked={preferences.showSources} onCheckedChange={(v) => void updatePreferences({ showSources: v })} />
              </Row>
              <Row label="Show verification and confidence" description="Whether the answer's claims were found in the evidence, and how confident SnapRAG is." htmlFor="show-conf">
                <Switch id="show-conf" checked={preferences.showConfidence} onCheckedChange={(v) => void updatePreferences({ showConfidence: v })} />
              </Row>
            </Section>
          </TabsContent>

          <TabsContent value="data" className="mt-6 space-y-6">
            <Section title="Your data">
              <Row label="Export everything" description="Profile, settings, documents list, conversations and feedback as one JSON file.">
                <Button variant="outline" onClick={() => (window.location.href = "/api/account/export")}>
                  <Download /> Export data
                </Button>
              </Row>
              <Row label="Clear conversation history" description="Permanently deletes every conversation and its memory. Your documents are kept.">
                <Button variant="destructive" onClick={() => setConfirmClear(true)}>
                  <Trash2 /> Clear history
                </Button>
              </Row>
            </Section>
          </TabsContent>
        </Tabs>
      </div>

      <ConfirmDialog
        open={confirmClear}
        onOpenChange={setConfirmClear}
        title="Delete all conversations?"
        description="Every conversation, message and memory snapshot is permanently removed. This cannot be undone."
        confirmLabel="Delete everything"
        onConfirm={async () => {
          try {
            const { deleted } = await api<{ deleted: number }>("/api/account/history", { method: "DELETE" });
            toast.success(`${deleted} conversation${deleted === 1 ? "" : "s"} deleted`);
            notifyConversationsChanged();
          } catch (e) {
            toast.error(e instanceof ApiError ? e.message : "Could not clear your history.");
          }
          setConfirmClear(false);
        }}
      />
    </div>
  );
}
