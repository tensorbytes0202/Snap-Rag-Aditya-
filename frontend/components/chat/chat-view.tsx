"use client";

import { BrainCircuit, Download, FileText } from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { CONVERSATIONS_CHANGED, notifyConversationsChanged, useUser } from "@/components/app/app-context";
import { Composer, type ComposerHandle } from "@/components/chat/composer";
import { AssistantMessage, UserMessage } from "@/components/chat/message";
import { SourcesPanel } from "@/components/chat/sources-panel";
import { Welcome } from "@/components/chat/welcome";
import { ErrorState } from "@/components/page-header";
import { Button, buttonVariants } from "@/components/ui/button";
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu";
import { Skeleton } from "@/components/ui/skeleton";
import {
  api,
  ApiError,
  streamChat,
  type AnswerMetadata,
  type ChatMessage,
  type DocumentItem,
  type StreamEvent,
} from "@/services/api-client";

type ConversationPayload = {
  conversation: { id: string; title: string; documentName: string | null };
  messages: Array<{ id: string; role: "USER" | "ASSISTANT"; content: string; createdAt: string; metadata: AnswerMetadata | null; feedback: "UP" | "DOWN" | null }>;
};

type MemoryInfo = { snapshots: number; headroom: number | null } | null;

export function ChatView({ conversationId: initialId, initialDocument }: { conversationId?: string; initialDocument?: string }) {
  const router = useRouter();
  const { user } = useUser();

  const [conversationId, setConversationId] = useState<string | null>(initialId ?? null);
  const [title, setTitle] = useState("New chat");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [loadingConversation, setLoadingConversation] = useState(Boolean(initialId));
  const [loadError, setLoadError] = useState<string | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [docsLoading, setDocsLoading] = useState(true);
  const [documentName, setDocumentName] = useState<string | null>(initialDocument ?? null);
  const [streaming, setStreaming] = useState(false);
  const [status, setStatus] = useState("");
  const [memory, setMemory] = useState<MemoryInfo>(null);
  const [sources, setSources] = useState<{ metadata: AnswerMetadata | null | undefined; focus?: { document: string; page: string | number } | null } | null>(null);

  const composer = useRef<ComposerHandle>(null);
  const scroller = useRef<HTMLDivElement>(null);
  const stick = useRef(true);
  const abort = useRef<AbortController | null>(null);
  const messagesRef = useRef<ChatMessage[]>([]);
  const idRef = useRef<string | null>(initialId ?? null);
  const documentRef = useRef<string | null>(initialDocument ?? null);

  // Keep the refs in step with state so async callbacks read the latest values.
  useEffect(() => {
    messagesRef.current = messages;
    documentRef.current = documentName;
  });

  // ------------------------------------------------------------------ loading

  const loadMemory = useCallback(async (id: string) => {
    try {
      const data = await api<{ available: boolean; snapshots: unknown[]; cqm: Array<{ headroom?: number }> }>(`/api/conversations/${id}/memory`);
      if (!data.available) return setMemory(null);
      const last = data.cqm[data.cqm.length - 1];
      setMemory({ snapshots: data.snapshots.length, headroom: typeof last?.headroom === "number" ? last.headroom : null });
    } catch {
      // The memory chip is informational; ignore failures.
    }
  }, []);

  const loadConversation = useCallback(
    async (id: string, silent = false) => {
      if (!silent) setLoadingConversation(true);
      try {
        const data = await api<ConversationPayload>(`/api/conversations/${id}`);
        setTitle(data.conversation.title);
        if (data.conversation.documentName) setDocumentName(data.conversation.documentName);
        setMessages(data.messages.map((m) => ({ id: m.id, role: m.role, content: m.content, createdAt: m.createdAt, metadata: m.metadata, feedback: m.feedback })));
        setLoadError(null);
        void loadMemory(id);
      } catch (error) {
        if (!silent) setLoadError(error instanceof ApiError ? error.message : "Could not load this conversation.");
      } finally {
        if (!silent) setLoadingConversation(false);
      }
    },
    [loadMemory],
  );

  const loadDocuments = useCallback(async () => {
    try {
      const data = await api<{ documents: DocumentItem[] }>("/api/documents");
      setDocuments(data.documents);
      return data.documents;
    } catch {
      return [];
    } finally {
      setDocsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (initialId) void loadConversation(initialId);
    void loadDocuments().then((docs) => {
      // New chats start on the most recently added indexed document.
      if (!documentRef.current) {
        const latest = docs.find((d) => d.processingStatus === "INDEXED");
        if (latest) setDocumentName((current) => current ?? latest.filename);
      }
    });
    return () => abort.current?.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // ---------------------------------------------------------------- scrolling

  useEffect(() => {
    const el = scroller.current;
    if (el && stick.current) el.scrollTo({ top: el.scrollHeight });
  }, [messages, status]);

  function onScroll() {
    const el = scroller.current;
    if (el) stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  }

  // ------------------------------------------------------------------ sending

  const patchLast = useCallback((patch: (m: ChatMessage) => ChatMessage) => {
    setMessages((list) => (list.length ? [...list.slice(0, -1), patch(list[list.length - 1])] : list));
  }, []);

  const send = useCallback(
    async (opts: { content?: string; regenerate?: boolean; editMessageId?: string }) => {
      if (abort.current && streaming) return;

      const previous = messagesRef.current;
      const stamp = Date.now();
      let base: ChatMessage[];
      let content = opts.content ?? "";

      if (opts.regenerate) {
        let end = previous.length;
        while (end > 0 && previous[end - 1].role === "ASSISTANT") end--;
        base = previous.slice(0, end);
        content = base[base.length - 1]?.content ?? "";
      } else if (opts.editMessageId) {
        const index = previous.findIndex((m) => m.id === opts.editMessageId);
        if (index < 0) return;
        base = [...previous.slice(0, index), { id: `tmp-u-${stamp}`, role: "USER", content }];
      } else {
        base = [...previous, { id: `tmp-u-${stamp}`, role: "USER", content }];
      }

      stick.current = true;
      setMessages([...base, { id: `tmp-a-${stamp}`, role: "ASSISTANT", content: "", streaming: true, metadata: {} }]);
      setStreaming(true);
      setStatus("Starting…");

      const controller = new AbortController();
      abort.current = controller;
      let sawSaved = false;

      const onEvent = (event: StreamEvent) => {
        switch (event.type) {
          case "init": {
            const id = String(event.conversationId);
            if (!idRef.current) {
              idRef.current = id;
              setConversationId(id);
              // Same page, new URL: no remount, so the stream keeps running.
              window.history.replaceState(null, "", `/chat/${id}`);
            }
            setMessages((list) => {
              const lastUser = [...list].reverse().find((m) => m.role === "USER");
              return lastUser && event.userMessageId ? list.map((m) => (m === lastUser ? { ...m, id: String(event.userMessageId) } : m)) : list;
            });
            notifyConversationsChanged();
            break;
          }
          case "step":
            setStatus(String(event.message));
            break;
          case "token":
            patchLast((m) => ({ ...m, content: m.content + String(event.token ?? "") }));
            break;
          case "citations":
            patchLast((m) => ({ ...m, metadata: { ...m.metadata, citations: event.citations as AnswerMetadata["citations"], sources: event.sources as AnswerMetadata["sources"] } }));
            break;
          case "verification":
            patchLast((m) => ({
              ...m,
              metadata: {
                ...m.metadata,
                verification: {
                  supported: event.supported as boolean | null,
                  complete: event.complete as boolean | null,
                  missingParts: event.missing_parts as string[] | undefined,
                },
                confidence: typeof event.confidence === "number" ? event.confidence : null,
              },
            }));
            break;
          case "revised":
            patchLast((m) => ({
              ...m,
              content: String(event.answer ?? m.content),
              metadata: {
                ...m.metadata,
                revised: true,
                citations: (event.citations as AnswerMetadata["citations"]) ?? m.metadata?.citations,
                sources: (event.sources as AnswerMetadata["sources"]) ?? m.metadata?.sources,
                verification: {
                  supported: event.supported as boolean | null,
                  complete: event.complete as boolean | null,
                  missingParts: event.missing_parts as string[] | undefined,
                },
                confidence: typeof event.confidence === "number" ? event.confidence : m.metadata?.confidence,
              },
            }));
            break;
          case "error":
            patchLast((m) => ({ ...m, error: String(event.message) }));
            break;
          case "saved":
            sawSaved = true;
            patchLast((m) => ({
              ...m,
              id: event.assistantMessageId ? String(event.assistantMessageId) : m.id,
              streaming: false,
              metadata: { ...m.metadata, stopped: Boolean(event.stopped) },
            }));
            break;
        }
      };

      try {
        await streamChat(
          {
            conversationId: idRef.current ?? undefined,
            content: opts.regenerate ? undefined : content,
            documentName: documentRef.current ?? undefined,
            regenerate: opts.regenerate,
            editMessageId: opts.editMessageId,
          },
          onEvent,
          controller.signal,
        );

        if (!sawSaved) {
          // Stopped, or the connection dropped: the server keeps what it had.
          patchLast((m) => ({ ...m, streaming: false, metadata: { ...m.metadata, stopped: true } }));
          if (idRef.current) setTimeout(() => void loadConversation(idRef.current!, true), 700);
        }
      } catch (error) {
        // The request never produced an answer, so the server history is unchanged.
        setMessages(previous);
        if (!opts.regenerate && !opts.editMessageId) composer.current?.setValue(content);
        toast.error(error instanceof ApiError ? error.message : "The answer could not be started.");
      } finally {
        setStreaming(false);
        setStatus("");
        abort.current = null;
        notifyConversationsChanged();
        const id = idRef.current;
        // A snapshot is taken after the answer, in the background; look a moment later.
        if (id) setTimeout(() => void loadMemory(id), 2500);
        // Pick up the generated title.
        if (id) void api<ConversationPayload>(`/api/conversations/${id}`).then((d) => setTitle(d.conversation.title)).catch(() => {});
      }
    },
    [loadConversation, loadMemory, patchLast, streaming],
  );

  const stop = useCallback(() => abort.current?.abort(), []);

  // -------------------------------------------------------------- shortcuts

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key === "Escape" && abort.current) {
        stop();
      } else if ((event.ctrlKey || event.metaKey) && event.shiftKey && event.key.toLowerCase() === "o") {
        event.preventDefault();
        router.push(`/chat?n=${Date.now()}`);
      } else if (event.key === "/" && !event.ctrlKey && !event.metaKey) {
        const target = event.target as HTMLElement;
        if (!/^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName) && !target.isContentEditable) {
          event.preventDefault();
          composer.current?.focus();
        }
      }
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [router, stop]);

  // Other tabs/components renaming this chat.
  useEffect(() => {
    const onChange = () => {
      const id = idRef.current;
      if (id && !abort.current) void api<ConversationPayload>(`/api/conversations/${id}`).then((d) => setTitle(d.conversation.title)).catch(() => {});
    };
    window.addEventListener(CONVERSATIONS_CHANGED, onChange);
    return () => window.removeEventListener(CONVERSATIONS_CHANGED, onChange);
  }, []);

  // ------------------------------------------------------------------ render

  const indexed = documents.filter((d) => d.processingStatus === "INDEXED");
  const hasDocument = Boolean(documentName && indexed.some((d) => d.filename === documentName));
  const empty = messages.length === 0 && !loadingConversation;
  const lastIndex = messages.length - 1;

  function pick(text: string) {
    if (hasDocument) void send({ content: text });
    else composer.current?.setValue(text);
  }

  return (
    <div className="flex h-full flex-col">
      <header className="flex h-12 shrink-0 items-center gap-3 border-b px-4">
        <h1 className="min-w-0 flex-1 truncate text-sm font-medium" title={title}>
          {conversationId ? title : "New chat"}
        </h1>

        {memory && conversationId ? (
          <Link
            href={`/memory?c=${conversationId}`}
            className="hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:text-foreground sm:inline-flex"
            title="Conversation memory: snapshots taken so far and the room left in the recent-turns context"
          >
            <BrainCircuit className="size-3.5" />
            {memory.snapshots} snapshot{memory.snapshots === 1 ? "" : "s"}
            {memory.headroom !== null ? ` · ${Math.round(memory.headroom * 100)}% headroom` : ""}
          </Link>
        ) : null}

        {documentName ? (
          <span className="hidden max-w-48 items-center gap-1.5 truncate rounded-full bg-muted px-2.5 py-1 text-xs text-muted-foreground md:inline-flex" title={documentName}>
            <FileText className="size-3.5 shrink-0" /> <span className="truncate">{documentName}</span>
          </span>
        ) : null}

        {conversationId && messages.length > 0 ? (
          <DropdownMenu>
            <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" aria-label="Export conversation" />}>
              <Download />
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" className="w-44">
              <DropdownMenuItem onClick={() => (window.location.href = `/api/conversations/${conversationId}/export?format=md`)}>Export as Markdown</DropdownMenuItem>
              <DropdownMenuItem onClick={() => (window.location.href = `/api/conversations/${conversationId}/export?format=json`)}>Export as JSON</DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        ) : null}
      </header>

      <div ref={scroller} onScroll={onScroll} className="min-h-0 flex-1 overflow-y-auto">
        {loadingConversation ? (
          <div className="mx-auto max-w-3xl space-y-8 px-4 py-8">
            <Skeleton className="ml-auto h-10 w-2/3" />
            <div className="flex gap-3">
              <Skeleton className="size-7 shrink-0 rounded-lg" />
              <div className="flex-1 space-y-2">
                <Skeleton className="h-4 w-full" />
                <Skeleton className="h-4 w-11/12" />
                <Skeleton className="h-4 w-3/4" />
              </div>
            </div>
          </div>
        ) : loadError ? (
          <div className="mx-auto max-w-md px-4 py-16">
            <ErrorState message={loadError} onRetry={initialId ? () => void loadConversation(initialId) : undefined} />
            <div className="mt-4 text-center">
              <Link href="/chat" className={buttonVariants({ variant: "outline" })}>
                Start a new chat
              </Link>
            </div>
          </div>
        ) : empty ? (
          <Welcome name={user.name} hasDocument={hasDocument} loading={docsLoading} onPick={pick} />
        ) : (
          <div className="mx-auto max-w-3xl space-y-8 px-4 py-8" aria-label="Conversation">
            {messages.map((message, index) =>
              message.role === "USER" ? (
                <UserMessage
                  key={message.id}
                  message={message}
                  canEdit={!streaming && !message.id.startsWith("tmp-")}
                  onEdit={(id, content) => void send({ editMessageId: id, content })}
                />
              ) : (
                <AssistantMessage
                  key={message.id}
                  message={message}
                  status={status}
                  isLast={index === lastIndex}
                  busy={streaming}
                  onRegenerate={() => void send({ regenerate: true })}
                  onOpenSources={(focus) => setSources({ metadata: message.metadata, focus })}
                />
              ),
            )}
            {/* The page was closed or reloaded before an answer was saved. */}
            {!streaming && lastIndex >= 0 && messages[lastIndex].role === "USER" && !messages[lastIndex].id.startsWith("tmp-") ? (
              <div role="status" className="flex items-center gap-3 rounded-xl border border-dashed px-4 py-3 text-sm text-muted-foreground">
                <span className="flex-1">This question has no saved answer, probably because the page was closed while it was being written.</span>
                <Button size="sm" variant="outline" onClick={() => void send({ regenerate: true })}>
                  Answer again
                </Button>
              </div>
            ) : null}
          </div>
        )}
      </div>

      <Composer
        ref={composer}
        documents={documents}
        documentName={documentName}
        onDocumentChange={setDocumentName}
        onDocumentUploaded={async () => {
          await loadDocuments();
        }}
        streaming={streaming}
        onSend={(text) => void send({ content: text })}
        onStop={stop}
        docsLoading={docsLoading}
      />

      <SourcesPanel open={sources !== null} onOpenChange={(open) => !open && setSources(null)} metadata={sources?.metadata} focus={sources?.focus} />
    </div>
  );
}
