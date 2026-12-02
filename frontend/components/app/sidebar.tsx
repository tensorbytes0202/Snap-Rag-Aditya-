"use client";

import {
  Archive,
  ArchiveRestore,
  BarChart3,
  BrainCircuit,
  ChevronDown,
  FolderOpen,
  History,
  Loader2,
  LogOut,
  MoreHorizontal,
  PenSquare,
  Pencil,
  Search,
  Settings,
  Trash2,
  X,
} from "lucide-react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { Logo } from "@/components/brand/logo";
import { useConversations, useUser } from "@/components/app/app-context";
import { ConfirmDialog, RenameDialog } from "@/components/app/conversation-dialogs";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Button } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { cn } from "@/lib/utils";
import { api, ApiError, type ConversationSummary } from "@/services/api-client";

const NAV = [
  { href: "/library", label: "Library", icon: FolderOpen },
  { href: "/history", label: "History", icon: History },
  { href: "/memory", label: "Memory", icon: BrainCircuit },
  { href: "/usage", label: "Usage", icon: BarChart3 },
] as const;

function group(items: ConversationSummary[]) {
  const startOfToday = new Date();
  startOfToday.setHours(0, 0, 0, 0);
  const weekAgo = startOfToday.getTime() - 6 * 86_400_000;

  const groups: Array<{ label: string; items: ConversationSummary[] }> = [
    { label: "Today", items: [] },
    { label: "Previous 7 days", items: [] },
    { label: "Older", items: [] },
  ];
  for (const item of items) {
    const time = new Date(item.updatedAt).getTime();
    groups[time >= startOfToday.getTime() ? 0 : time >= weekAgo ? 1 : 2].items.push(item);
  }
  return groups.filter((g) => g.items.length);
}

export function ConversationRow({ conversation, active, onNavigate }: { conversation: ConversationSummary; active: boolean; onNavigate?: () => void }) {
  const { rename, setArchived, remove } = useConversations();
  const router = useRouter();
  const [renaming, setRenaming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const archived = conversation.archivedAt !== null;

  async function run(action: () => Promise<void>, success?: string) {
    try {
      await action();
      if (success) toast.success(success);
    } catch (error) {
      toast.error(error instanceof ApiError ? error.message : "That did not work. Please try again.");
    }
  }

  return (
    <>
      <div
        className={cn(
          "group/row relative flex items-center rounded-lg text-sm transition-colors hover:bg-sidebar-accent",
          active && "bg-sidebar-accent text-sidebar-accent-foreground",
        )}
      >
        <Link
          href={`/chat/${conversation.id}`}
          onClick={onNavigate}
          className="min-w-0 flex-1 truncate px-3 py-2"
          title={conversation.title}
          aria-current={active ? "page" : undefined}
        >
          {conversation.title}
        </Link>
        <DropdownMenu>
          <DropdownMenuTrigger
            render={
              <Button
                variant="ghost"
                size="icon-xs"
                aria-label={`Actions for ${conversation.title}`}
                className="mr-1 shrink-0 opacity-100 md:opacity-0 md:group-focus-within/row:opacity-100 md:group-hover/row:opacity-100 data-popup-open:opacity-100"
              />
            }
          >
            <MoreHorizontal />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" className="w-44">
            <DropdownMenuItem onClick={() => setRenaming(true)}>
              <Pencil /> Rename
            </DropdownMenuItem>
            <DropdownMenuItem onClick={() => run(() => setArchived(conversation.id, !archived), archived ? "Conversation restored" : "Conversation archived")}>
              {archived ? <ArchiveRestore /> : <Archive />} {archived ? "Unarchive" : "Archive"}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem variant="destructive" onClick={() => setDeleting(true)}>
              <Trash2 /> Delete
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>

      <RenameDialog
        open={renaming}
        onOpenChange={setRenaming}
        initial={conversation.title}
        onSave={(title) => run(() => rename(conversation.id, title), "Renamed")}
      />
      <ConfirmDialog
        open={deleting}
        onOpenChange={setDeleting}
        title="Delete this conversation?"
        description="The messages and the conversation's memory are permanently removed. This cannot be undone."
        confirmLabel="Delete"
        onConfirm={() =>
          run(async () => {
            await remove(conversation.id);
            if (active) router.replace("/chat");
          }, "Conversation deleted")
        }
      />
    </>
  );
}

export function SidebarContent({ onNavigate }: { onNavigate?: () => void }) {
  const pathname = usePathname();
  const router = useRouter();
  const { user } = useUser();
  const { items, loading, hasMore, loadMore, query, setQuery, archived, loadArchived } = useConversations();
  const [showArchived, setShowArchived] = useState(false);
  const [loadingMore, setLoadingMore] = useState(false);
  const [loggingOut, setLoggingOut] = useState(false);

  const activeId = pathname.startsWith("/chat/") ? pathname.split("/")[2] : null;
  const groups = useMemo(() => group(items), [items]);

  useEffect(() => {
    if (showArchived && archived === null) void loadArchived().catch(() => toast.error("Could not load archived conversations."));
  }, [showArchived, archived, loadArchived]);

  async function logout() {
    setLoggingOut(true);
    try {
      await api("/api/auth/logout", { method: "POST" });
    } finally {
      window.location.href = "/login";
    }
  }

  function newChat() {
    onNavigate?.();
    router.push(`/chat?n=${Date.now()}`);
  }

  const initials = user.name
    .split(/\s+/)
    .map((p) => p[0])
    .slice(0, 2)
    .join("")
    .toUpperCase();

  return (
    <div className="flex h-full flex-col bg-sidebar text-sidebar-foreground">
      <div className="flex items-center justify-between px-4 pt-4 pb-3">
        <Logo href="/chat" />
      </div>

      <div className="space-y-2 px-3">
        <Button onClick={newChat} variant="outline" className="h-9 w-full justify-start gap-2">
          <PenSquare /> New chat
        </Button>
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search conversations"
            aria-label="Search conversations"
            className="h-9 pr-8 pl-8"
          />
          {query ? (
            <button onClick={() => setQuery("")} aria-label="Clear search" className="absolute top-1/2 right-2 -translate-y-1/2 text-muted-foreground hover:text-foreground">
              <X className="size-4" />
            </button>
          ) : null}
        </div>
      </div>

      <nav className="mt-3 space-y-0.5 px-3" aria-label="Main">
        {NAV.map(({ href, label, icon: Icon }) => (
          <Link
            key={href}
            href={href}
            onClick={onNavigate}
            aria-current={pathname === href ? "page" : undefined}
            className={cn(
              "flex items-center gap-2.5 rounded-lg px-3 py-2 text-sm text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground",
              pathname === href && "bg-sidebar-accent font-medium text-foreground",
            )}
          >
            <Icon className="size-4" /> {label}
          </Link>
        ))}
      </nav>

      <div className="mt-3 min-h-0 flex-1 overflow-y-auto px-3 pb-3" aria-label="Conversations">
        {loading ? (
          <div className="space-y-2 pt-2">
            {Array.from({ length: 6 }).map((_, i) => (
              <Skeleton key={i} className="h-8 w-full" />
            ))}
          </div>
        ) : groups.length === 0 ? (
          <p className="px-3 py-6 text-center text-sm text-muted-foreground">
            {query ? "No conversations match your search." : "Your conversations will appear here."}
          </p>
        ) : (
          groups.map((g) => (
            <section key={g.label} className="mb-3">
              <h2 className="px-3 pb-1 text-xs font-medium text-muted-foreground">{g.label}</h2>
              {g.items.map((c) => (
                <ConversationRow key={c.id} conversation={c} active={c.id === activeId} onNavigate={onNavigate} />
              ))}
            </section>
          ))
        )}

        {hasMore ? (
          <Button
            variant="ghost"
            size="sm"
            className="w-full"
            disabled={loadingMore}
            onClick={async () => {
              setLoadingMore(true);
              try {
                await loadMore();
              } finally {
                setLoadingMore(false);
              }
            }}
          >
            {loadingMore ? <Loader2 className="animate-spin" /> : null} Show more
          </Button>
        ) : null}

        {!query ? (
          <section className="mt-2 border-t pt-2">
            <button
              onClick={() => setShowArchived((v) => !v)}
              aria-expanded={showArchived}
              className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm text-muted-foreground hover:bg-sidebar-accent hover:text-foreground"
            >
              <Archive className="size-4" /> Archived
              <ChevronDown className={cn("ml-auto size-4 transition-transform", showArchived && "rotate-180")} />
            </button>
            {showArchived ? (
              archived === null ? (
                <Skeleton className="mx-3 mt-1 h-8" />
              ) : archived.length === 0 ? (
                <p className="px-3 py-2 text-xs text-muted-foreground">No archived conversations.</p>
              ) : (
                archived.map((c) => <ConversationRow key={c.id} conversation={c} active={c.id === activeId} onNavigate={onNavigate} />)
              )
            ) : null}
          </section>
        ) : null}
      </div>

      <div className="border-t p-3">
        <DropdownMenu>
          <DropdownMenuTrigger
            render={
              <button className="flex w-full items-center gap-3 rounded-lg p-2 text-left transition-colors hover:bg-sidebar-accent" aria-label="Account menu" />
            }
          >
            <Avatar className="size-8">
              <AvatarFallback className="bg-primary/15 text-xs font-medium text-primary">{initials || "U"}</AvatarFallback>
            </Avatar>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">{user.name}</span>
              <span className="block truncate text-xs text-muted-foreground">{user.email}</span>
            </span>
          </DropdownMenuTrigger>
          <DropdownMenuContent align="start" side="top" className="w-56">
            <DropdownMenuItem onClick={() => { onNavigate?.(); router.push("/settings"); }}>
              <Settings /> Settings
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem onClick={logout} disabled={loggingOut}>
              <LogOut /> Log out
            </DropdownMenuItem>
          </DropdownMenuContent>
        </DropdownMenu>
      </div>
    </div>
  );
}
