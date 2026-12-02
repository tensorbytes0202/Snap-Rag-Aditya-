"use client";

import { FileText, MessageSquare, MessagesSquare, ThumbsUp } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";
import { EmptyState, ErrorState, PageHeader } from "@/components/page-header";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import { formatDateTime, relativeTime } from "@/lib/format";
import { api, ApiError } from "@/services/api-client";

type Usage = {
  totals: {
    questions: number;
    answers: number;
    conversations: number;
    archivedConversations: number;
    documents: number;
    indexedDocuments: number;
    feedbackUp: number;
    feedbackDown: number;
  };
  questionsPerDay: Array<{ date: string; count: number }>;
  recentConversations: Array<{ id: string; title: string; updatedAt: string }>;
  lastActiveAt: string | null;
  quota: ({ guest: boolean } & Record<string, number | boolean>) | null;
};

function Stat({ label, value, hint, icon: Icon }: { label: string; value: number; hint?: string; icon: React.ComponentType<{ className?: string }> }) {
  return (
    <div className="rounded-xl border bg-card p-4">
      <Icon className="size-4 text-muted-foreground" />
      <p className="mt-3 text-3xl font-semibold tabular-nums">{value.toLocaleString()}</p>
      <p className="text-sm text-muted-foreground">{label}</p>
      {hint ? <p className="mt-1 text-xs text-muted-foreground">{hint}</p> : null}
    </div>
  );
}

function Bars({ data }: { data: Usage["questionsPerDay"] }) {
  const max = Math.max(1, ...data.map((d) => d.count));
  return (
    <div>
      <div className="flex h-36 items-end gap-1.5" role="img" aria-label="Questions asked per day over the last 14 days">
        {data.map((d) => (
          <div key={d.date} className="group relative flex h-full flex-1 items-end">
            <div className="w-full rounded-t bg-primary/80 transition-colors group-hover:bg-primary" style={{ height: `${Math.max(d.count ? 6 : 2, (d.count / max) * 100)}%`, opacity: d.count ? 1 : 0.25 }} />
            <span className="pointer-events-none absolute -top-6 left-1/2 -translate-x-1/2 rounded bg-popover px-1.5 py-0.5 text-xs whitespace-nowrap opacity-0 shadow ring-1 ring-foreground/10 group-hover:opacity-100">
              {d.count} · {new Date(d.date + "T00:00").toLocaleDateString(undefined, { month: "short", day: "numeric" })}
            </span>
          </div>
        ))}
      </div>
      <div className="mt-2 flex justify-between text-xs text-muted-foreground">
        <span>{new Date(data[0].date + "T00:00").toLocaleDateString(undefined, { month: "short", day: "numeric" })}</span>
        <span>Today</span>
      </div>
    </div>
  );
}

export function UsageView() {
  const [data, setData] = useState<Usage | null>(null);
  const [error, setError] = useState<string | null>(null);

  function load() {
    setError(null);
    api<Usage>("/api/usage")
      .then(setData)
      .catch((e) => setError(e instanceof ApiError ? e.message : "Could not load your usage."));
  }
  useEffect(load, []);

  const quota = data?.quota;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6">
        <PageHeader title="Usage" description="What you have done in SnapRAG. All numbers come straight from your account's data." />

        {error ? (
          <ErrorState message={error} onRetry={load} />
        ) : data === null ? (
          <div className="space-y-4">
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              {Array.from({ length: 4 }).map((_, i) => (
                <Skeleton key={i} className="h-32 rounded-xl" />
              ))}
            </div>
            <Skeleton className="h-52 rounded-2xl" />
          </div>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Stat label="Questions asked" value={data.totals.questions} icon={MessageSquare} />
              <Stat label="Conversations" value={data.totals.conversations} hint={data.totals.archivedConversations ? `${data.totals.archivedConversations} archived` : undefined} icon={MessagesSquare} />
              <Stat label="Documents" value={data.totals.documents} hint={`${data.totals.indexedDocuments} indexed`} icon={FileText} />
              <Stat label="Answers rated" value={data.totals.feedbackUp + data.totals.feedbackDown} hint={`${data.totals.feedbackUp} helpful · ${data.totals.feedbackDown} not`} icon={ThumbsUp} />
            </div>

            <section className="rounded-2xl border bg-card p-5">
              <h2 className="font-medium">Questions per day</h2>
              <p className="mb-5 text-sm text-muted-foreground">Last 14 days{data.lastActiveAt ? ` · last active ${relativeTime(data.lastActiveAt)}` : ""}</p>
              {data.totals.questions === 0 ? <p className="py-8 text-center text-sm text-muted-foreground">No questions yet.</p> : <Bars data={data.questionsPerDay} />}
            </section>

            <section className="rounded-2xl border bg-card p-5">
              <h2 className="font-medium">Limits</h2>
              {quota?.guest ? (
                <div className="mt-4 space-y-4">
                  {(
                    [
                      ["Questions", quota.queries_used as number, quota.query_limit as number],
                      ["PDF uploads", quota.uploads_used as number, quota.upload_limit as number],
                    ] as const
                  ).map(([label, used, limit]) => (
                    <div key={label}>
                      <div className="mb-1.5 flex justify-between text-sm">
                        <span>{label}</span>
                        <span className="tabular-nums text-muted-foreground">
                          {used} of {limit} used · {Math.max(0, limit - used)} left
                        </span>
                      </div>
                      <Progress value={(used / limit) * 100} />
                    </div>
                  ))}
                </div>
              ) : quota ? (
                <p className="mt-2 text-sm text-muted-foreground">Your account has no question or upload quota. Only per-minute rate limits protect the service.</p>
              ) : (
                <p className="mt-2 text-sm text-muted-foreground">Quota information is unavailable right now because the AI service did not respond.</p>
              )}
            </section>

            <section>
              <h2 className="mb-3 font-medium">Recent activity</h2>
              {data.recentConversations.length === 0 ? (
                <EmptyState icon={MessagesSquare} title="Nothing yet" description="Your latest conversations will be listed here." />
              ) : (
                <ul className="divide-y rounded-xl border bg-card">
                  {data.recentConversations.map((c) => (
                    <li key={c.id}>
                      <Link href={`/chat/${c.id}`} className="flex items-center justify-between gap-4 px-4 py-3 text-sm transition-colors hover:bg-muted/50">
                        <span className="truncate font-medium">{c.title}</span>
                        <span className="shrink-0 text-xs text-muted-foreground" title={formatDateTime(c.updatedAt)}>
                          {relativeTime(c.updatedAt)}
                        </span>
                      </Link>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </>
        )}
      </div>
    </div>
  );
}
