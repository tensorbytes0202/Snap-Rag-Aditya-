"use client";

import { Archive, ArchiveRestore, Loader2, MessageSquare, Pencil, Search, Trash2 } from "lucide-react";
import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { toast } from "sonner";
import { notifyConversationsChanged } from "@/components/app/app-context";
import { ConfirmDialog, RenameDialog } from "@/components/app/conversation-dialogs";
import { EmptyState, ErrorState, PageHeader } from "@/components/page-header";
import { Badge } from "@/components/ui/badge";
import { Button, buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { formatDateTime } from "@/lib/format";
import { api, ApiError, type ConversationSummary } from "@/services/api-client";

type Row = ConversationSummary;
type Sort = "recent" | "oldest" | "title";
type Scope = "active" | "archived";

export function HistoryView() {
  const [rows, setRows] = useState<Row[] | null>(null);
  const [cursor, setCursor] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [debounced, setDebounced] = useState("");
  const [scope, setScope] = useState<Scope>("active");
  const [sort, setSort] = useState<Sort>("recent");
  const [loadingMore, setLoadingMore] = useState(false);
  const [renaming, setRenaming] = useState<Row | null>(null);
  const [deleting, setDeleting] = useState<Row | null>(null);

  useEffect(() => {
    const t = setTimeout(() => setDebounced(query.trim()), 250);
    return () => clearTimeout(t);
  }, [query]);

  const fetchPage = useCallback(
    async (after?: string | null) => {
      const params = new URLSearchParams({ limit: "30", archived: String(scope === "archived") });
      if (debounced) params.set("q", debounced);
      if (after) params.set("cursor", after);
      return api<{ conversations: Row[]; nextCursor: string | null }>(`/api/conversations?${params}`);
    },
    [scope, debounced],
  );

  const load = useCallback(async () => {
    setRows(null);
    try {
      const page = await fetchPage();
      setRows(page.conversations);
      setCursor(page.nextCursor);
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not load your history.");
    }
  }, [fetchPage]);

  useEffect(() => {
    void load();
  }, [load]);

  async function more() {
    setLoadingMore(true);
    try {
      const page = await fetchPage(cursor);
      setRows((r) => [...(r ?? []), ...page.conversations]);
      setCursor(page.nextCursor);
    } catch (e) {
      toast.error(e instanceof ApiError ? e.message : "Could not load more.");
    } finally {
      setLoadingMore(false);
    }
  }

  async function act(action: () => Promise<unknown>, success: string) {
    try {
      await action();
      toast.success(success);
      notifyConversationsChanged();
    } catch (e) {
      toast.error(e instanceof ApiError ? e.message : "That did not work. Please try again.");
    }
  }

  const sorted = rows
    ? [...rows].sort((a, b) =>
        sort === "title" ? a.title.localeCompare(b.title) : sort === "oldest" ? +new Date(a.updatedAt) - +new Date(b.updatedAt) : +new Date(b.updatedAt) - +new Date(a.updatedAt),
      )
    : null;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6">
        <PageHeader title="Chat history" description="Every conversation you have had. Search inside titles and messages." />

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
          <div className="relative flex-1">
            <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search conversations and messages" aria-label="Search conversations" className="h-9 pl-9" />
          </div>
          <div className="flex items-center gap-2">
            <div className="inline-flex rounded-lg border p-0.5" role="group" aria-label="Show">
              {(["active", "archived"] as const).map((s) => (
                <Button key={s} size="sm" variant={scope === s ? "secondary" : "ghost"} onClick={() => setScope(s)} aria-pressed={scope === s}>
                  {s === "active" ? "Active" : "Archived"}
                </Button>
              ))}
            </div>
            <label className="text-sm text-muted-foreground">
              <span className="sr-only">Sort by</span>
              <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} className="h-8 rounded-lg border bg-background px-2 text-sm text-foreground">
                <option value="recent">Recent activity</option>
                <option value="oldest">Oldest activity</option>
                <option value="title">Title (A–Z)</option>
              </select>
            </label>
          </div>
        </div>

        {error ? (
          <ErrorState message={error} onRetry={() => void load()} />
        ) : sorted === null ? (
          <div className="space-y-2">
            {Array.from({ length: 5 }).map((_, i) => (
              <Skeleton key={i} className="h-16 w-full rounded-xl" />
            ))}
          </div>
        ) : sorted.length === 0 ? (
          <EmptyState
            icon={MessageSquare}
            title={debounced ? "No conversations match" : scope === "archived" ? "Nothing archived" : "No conversations yet"}
            description={debounced ? "Try different words." : scope === "archived" ? "Archived conversations appear here." : "Start a chat from your Library or the New chat button."}
            action={scope === "active" && !debounced ? <Link href="/chat" className={buttonVariants()}>Start a chat</Link> : undefined}
          />
        ) : (
          <>
            <ul className="space-y-2">
              {sorted.map((row) => (
                <li key={row.id} className="flex items-center gap-2 rounded-xl border bg-card p-2 pl-4 transition-colors hover:border-primary/40">
                  <Link href={`/chat/${row.id}`} className="min-w-0 flex-1 py-1.5">
                    <p className="truncate font-medium">{row.title}</p>
                    <p className="mt-0.5 flex flex-wrap items-center gap-x-2 text-xs text-muted-foreground">
                      <span>{formatDateTime(row.updatedAt)}</span>
                      {typeof row.messageCount === "number" ? <span>· {row.messageCount} messages</span> : null}
                      {row.documentName ? <Badge variant="secondary" className="max-w-48 truncate">{row.documentName}</Badge> : null}
                    </p>
                  </Link>
                  <Button variant="ghost" size="icon-sm" aria-label={`Rename ${row.title}`} onClick={() => setRenaming(row)}>
                    <Pencil />
                  </Button>
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label={`${row.archivedAt ? "Unarchive" : "Archive"} ${row.title}`}
                    onClick={() =>
                      void act(async () => {
                        await api(`/api/conversations/${row.id}`, { method: "PATCH", json: { archived: !row.archivedAt } });
                        setRows((r) => r && r.filter((x) => x.id !== row.id));
                      }, row.archivedAt ? "Conversation restored" : "Conversation archived")
                    }
                  >
                    {row.archivedAt ? <ArchiveRestore /> : <Archive />}
                  </Button>
                  <Button variant="ghost" size="icon-sm" aria-label={`Delete ${row.title}`} onClick={() => setDeleting(row)}>
                    <Trash2 />
                  </Button>
                </li>
              ))}
            </ul>
            {cursor ? (
              <div className="flex justify-center">
                <Button variant="outline" onClick={more} disabled={loadingMore}>
                  {loadingMore ? <Loader2 className="animate-spin" /> : null} Load more
                </Button>
              </div>
            ) : null}
          </>
        )}
      </div>

      <RenameDialog
        open={renaming !== null}
        onOpenChange={(open) => !open && setRenaming(null)}
        initial={renaming?.title ?? ""}
        onSave={(title) =>
          act(async () => {
            await api(`/api/conversations/${renaming!.id}`, { method: "PATCH", json: { title } });
            setRows((r) => r && r.map((x) => (x.id === renaming!.id ? { ...x, title } : x)));
          }, "Renamed")
        }
      />
      <ConfirmDialog
        open={deleting !== null}
        onOpenChange={(open) => !open && setDeleting(null)}
        title="Delete this conversation?"
        description="The messages and the conversation's memory are permanently removed. This cannot be undone."
        confirmLabel="Delete"
        onConfirm={async () => {
          const target = deleting!;
          await act(async () => {
            await api(`/api/conversations/${target.id}`, { method: "DELETE" });
            setRows((r) => r && r.filter((x) => x.id !== target.id));
          }, "Conversation deleted");
          setDeleting(null);
        }}
      />
    </div>
  );
}
