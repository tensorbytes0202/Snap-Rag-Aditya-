"use client";

import { BrainCircuit, ChevronDown, FileClock, Hash, Layers, MessageSquare, Search } from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { LineChart } from "@/components/charts/line-chart";
import { EmptyState, ErrorState, PageHeader } from "@/components/page-header";
import { Badge } from "@/components/ui/badge";
import { buttonVariants } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { formatDate } from "@/lib/format";
import { cn } from "@/lib/utils";
import { api, ApiError, type ConversationSummary } from "@/services/api-client";

type Snapshot = {
  seq: number;
  from_turn: number;
  to_turn: number;
  state_hash: string;
  prev_hash?: string | null;
  facets: Record<string, unknown[]>;
  meta?: { compression?: number } & Record<string, unknown>;
};
type StateItem = { kind?: string; text?: string; turn?: number; status?: string };
type MemoryData = {
  available: boolean;
  cqm: Array<{ turn?: number; cis?: number; headroom?: number }>;
  snapshots: Snapshot[];
  state: StateItem[];
  stateVersions: number;
  handoff: string;
};

/** One facet entry as a line of text (facts, entities, decisions, questions...). */
function itemText(item: unknown): string {
  if (typeof item === "string") return item;
  if (item && typeof item === "object") {
    const o = item as Record<string, unknown>;
    const main = (o.text ?? o.name ?? o.topic ?? "") as string;
    const note = typeof o.status === "string" ? ` (${o.status})` : "";
    return main ? main + note : JSON.stringify(item);
  }
  return String(item);
}

const FACET_LABELS: Record<string, string> = {
  facts: "Facts",
  entities: "Entities",
  decisions: "Decisions",
  open_questions: "Open questions",
  user_facts: "Stated by you",
  asked: "Questions asked",
};

const KIND_LABELS: Record<string, string> = { decision: "Decision", user_fact: "You stated", open_question: "Open question" };

export function MemoryView({ initialId }: { initialId?: string }) {
  const [conversations, setConversations] = useState<ConversationSummary[] | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(initialId ?? null);
  const [filter, setFilter] = useState("");
  const [memory, setMemory] = useState<MemoryData | null>(null);
  const [memoryError, setMemoryError] = useState<string | null>(null);
  const [search, setSearch] = useState("");

  useEffect(() => {
    api<{ conversations: ConversationSummary[] }>("/api/conversations?limit=100")
      .then((d) => {
        setConversations(d.conversations);
        setSelected((current) => current ?? d.conversations[0]?.id ?? null);
      })
      .catch((e) => setListError(e instanceof ApiError ? e.message : "Could not load conversations."));
  }, []);

  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setMemory(null);
    setMemoryError(null);
    api<MemoryData>(`/api/conversations/${selected}/memory`)
      .then((d) => !cancelled && setMemory(d))
      .catch((e) => !cancelled && setMemoryError(e instanceof ApiError ? e.message : "Could not load this conversation's memory."));
    return () => {
      cancelled = true;
    };
  }, [selected]);

  const visible = conversations?.filter((c) => c.title.toLowerCase().includes(filter.trim().toLowerCase())) ?? [];
  const q = search.trim().toLowerCase();

  const matchingSnapshots = useMemo(() => {
    if (!memory) return [];
    if (!q) return memory.snapshots;
    return memory.snapshots.filter((s) => Object.values(s.facets).some((items) => items.some((i) => itemText(i).toLowerCase().includes(q))));
  }, [memory, q]);

  const matchingState = useMemo(() => (memory ? memory.state.filter((i) => !q || (i.text ?? "").toLowerCase().includes(q)) : []), [memory, q]);

  const current = conversations?.find((c) => c.id === selected);

  return (
    <div className="flex h-full flex-col md:flex-row">
      <aside className="flex max-h-56 shrink-0 flex-col border-b md:max-h-none md:w-72 md:border-r md:border-b-0">
        <div className="p-3">
          <div className="relative">
            <Search className="pointer-events-none absolute top-1/2 left-2.5 size-4 -translate-y-1/2 text-muted-foreground" />
            <Input value={filter} onChange={(e) => setFilter(e.target.value)} placeholder="Find a conversation" aria-label="Find a conversation" className="h-9 pl-8" />
          </div>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-3">
          {listError ? (
            <p className="px-2 text-sm text-destructive">{listError}</p>
          ) : conversations === null ? (
            <div className="space-y-2 px-1">
              {Array.from({ length: 5 }).map((_, i) => (
                <Skeleton key={i} className="h-10" />
              ))}
            </div>
          ) : visible.length === 0 ? (
            <p className="px-3 py-6 text-center text-sm text-muted-foreground">No conversations.</p>
          ) : (
            visible.map((c) => (
              <button
                key={c.id}
                onClick={() => setSelected(c.id)}
                aria-current={c.id === selected}
                className={cn("block w-full rounded-lg px-3 py-2 text-left text-sm transition-colors hover:bg-muted", c.id === selected && "bg-muted font-medium")}
              >
                <span className="block truncate">{c.title}</span>
                <span className="block text-xs font-normal text-muted-foreground">{formatDate(c.updatedAt)}</span>
              </button>
            ))
          )}
        </div>
      </aside>

      <section className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl space-y-6 px-4 py-8 sm:px-6">
          <PageHeader
            title="Memory"
            description="How SnapRAG remembers a conversation: context quality over time, the snapshots it compressed old turns into, and the verified state it carries forward."
            actions={
              selected ? (
                <Link href={`/chat/${selected}`} className={buttonVariants({ variant: "outline", size: "sm" })}>
                  <MessageSquare /> Open chat
                </Link>
              ) : null
            }
          />

          {!selected ? (
            <EmptyState icon={BrainCircuit} title="No conversation selected" description="Start a chat and its memory will appear here once it grows." action={<Link href="/chat" className={buttonVariants()}>Start a chat</Link>} />
          ) : memoryError ? (
            <ErrorState message={memoryError} />
          ) : memory === null ? (
            <div className="space-y-4">
              <Skeleton className="h-24 rounded-xl" />
              <Skeleton className="h-48 rounded-xl" />
            </div>
          ) : !memory.available ? (
            <EmptyState icon={BrainCircuit} title="No memory yet" description={`“${current?.title ?? "This conversation"}” has no recorded turns. Memory starts once you ask a question.`} />
          ) : (
            <>
              {/* ------------------------------------------------ overview */}
              <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                {[
                  { label: "Snapshots", value: memory.snapshots.length, icon: Layers },
                  { label: "Turns measured", value: memory.cqm.length, icon: FileClock },
                  { label: "State items", value: memory.state.length, icon: BrainCircuit },
                  { label: "State versions", value: memory.stateVersions, icon: Hash },
                ].map(({ label, value, icon: Icon }) => (
                  <div key={label} className="rounded-xl border bg-card p-4">
                    <Icon className="size-4 text-muted-foreground" />
                    <p className="mt-3 text-2xl font-semibold tabular-nums">{value}</p>
                    <p className="text-xs text-muted-foreground">{label}</p>
                  </div>
                ))}
              </div>

              <p className="rounded-xl border bg-muted/40 px-4 py-3 text-sm text-muted-foreground" role="status">
                <span className="font-medium text-foreground">Status: </span>
                {memory.snapshots.length > 0
                  ? "Older turns have been compressed into snapshots. Recalled facts are verified against the original conversation and document pages before use."
                  : "No snapshot yet. The conversation is still short enough to be passed along as it is; a snapshot is taken when the context fills up or its quality drops."}
              </p>

              {memory.cqm.length > 0 ? (
                <div className="rounded-2xl border bg-card p-5">
                  <h2 className="font-medium">Context quality</h2>
                  <p className="mb-4 text-sm text-muted-foreground">
                    The quality index (CIS) combines grounding, headroom, coherence and contradiction. A snapshot is taken when headroom or CIS drops below its threshold.
                  </p>
                  <LineChart
                    series={[
                      { label: "CIS", values: memory.cqm.map((r) => r.cis ?? null), className: "text-primary" },
                      { label: "Headroom", values: memory.cqm.map((r) => r.headroom ?? null), className: "text-emerald-600 dark:text-emerald-400" },
                    ]}
                  />
                </div>
              ) : null}

              {/* ---------------------------------------------- search */}
              <div className="relative max-w-sm">
                <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
                <Input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search this memory" aria-label="Search this memory" className="h-9 pl-9" />
              </div>

              {/* -------------------------------------------- snapshots */}
              <div>
                <h2 className="mb-3 font-medium">Snapshots</h2>
                {matchingSnapshots.length === 0 ? (
                  <p className="rounded-xl border border-dashed px-4 py-8 text-center text-sm text-muted-foreground">
                    {q ? "No snapshot mentions that." : "None yet."}
                  </p>
                ) : (
                  <ul className="space-y-2">
                    {matchingSnapshots.map((s) => (
                      <li key={s.state_hash}>
                        <details className="group rounded-xl border bg-card" open={Boolean(q)}>
                          <summary className="flex cursor-pointer list-none items-center gap-3 px-4 py-3 text-sm">
                            <Badge variant="secondary">#{s.seq}</Badge>
                            <span className="font-medium">
                              Turns {s.from_turn}–{s.to_turn}
                            </span>
                            {typeof s.meta?.compression === "number" ? <span className="text-muted-foreground">{s.meta.compression}× compression</span> : null}
                            <code className="ml-auto hidden text-xs text-muted-foreground sm:inline">{s.state_hash.slice(0, 10)}</code>
                            <ChevronDown className="size-4 text-muted-foreground transition-transform group-open:rotate-180" />
                          </summary>
                          <div className="space-y-4 border-t px-4 py-4 text-sm">
                            {Object.entries(s.facets)
                              .filter(([, items]) => items.length > 0)
                              .map(([facet, items]) => (
                                <div key={facet}>
                                  <h3 className="mb-1.5 text-xs font-medium tracking-wide text-muted-foreground uppercase">{FACET_LABELS[facet] ?? facet}</h3>
                                  <ul className="list-disc space-y-1 pl-5">
                                    {items.map((item, i) => (
                                      <li key={i} className={cn(q && itemText(item).toLowerCase().includes(q) && "rounded bg-primary/10")}>
                                        {itemText(item)}
                                      </li>
                                    ))}
                                  </ul>
                                </div>
                              ))}
                            <p className="text-xs text-muted-foreground">
                              Hash {s.state_hash.slice(0, 16)}… · previous {s.prev_hash ? s.prev_hash.slice(0, 16) + "…" : "none (first snapshot)"}. Snapshots are immutable and hash-chained, so they cannot be edited or restored.
                            </p>
                          </div>
                        </details>
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              {/* ------------------------------------------ conversation state */}
              <div>
                <h2 className="mb-1 font-medium">Conversation state</h2>
                <p className="mb-3 text-sm text-muted-foreground">Your decisions, stated facts and open questions, kept on every turn once checked against what you actually said.</p>
                {matchingState.length === 0 ? (
                  <p className="rounded-xl border border-dashed px-4 py-8 text-center text-sm text-muted-foreground">{q ? "Nothing matches." : "Nothing recorded yet."}</p>
                ) : (
                  <ul className="divide-y rounded-xl border bg-card">
                    {matchingState.map((item, i) => (
                      <li key={i} className="flex items-start gap-3 px-4 py-3 text-sm">
                        <Badge variant="secondary" className="mt-0.5 shrink-0">
                          {KIND_LABELS[item.kind ?? ""] ?? item.kind}
                        </Badge>
                        <span className="min-w-0 flex-1">{item.text}</span>
                        {typeof item.turn === "number" ? <span className="shrink-0 text-xs text-muted-foreground">turn {item.turn}</span> : null}
                      </li>
                    ))}
                  </ul>
                )}
              </div>

              {memory.handoff ? (
                <details className="group rounded-xl border bg-card">
                  <summary className="flex cursor-pointer list-none items-center justify-between px-4 py-3 text-sm font-medium">
                    Hand-off document
                    <ChevronDown className="size-4 text-muted-foreground transition-transform group-open:rotate-180" />
                  </summary>
                  <pre className="overflow-x-auto border-t px-4 py-4 text-xs leading-relaxed whitespace-pre-wrap">{memory.handoff}</pre>
                </details>
              ) : null}
            </>
          )}
        </div>
      </section>
    </div>
  );
}
