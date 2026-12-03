"use client";

import { AlertTriangle, Check, Copy, FileText, Pencil, RefreshCw, ShieldAlert, ShieldCheck, ThumbsDown, ThumbsUp, Square } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { useUser } from "@/components/app/app-context";
import { LogoMark } from "@/components/brand/logo";
import { Markdown } from "@/components/chat/markdown";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { api, ApiError, type ChatMessage } from "@/services/api-client";

function IconAction({ label, onClick, children, active, disabled }: { label: string; onClick: () => void; children: React.ReactNode; active?: boolean; disabled?: boolean }) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Button variant="ghost" size="icon-sm" onClick={onClick} disabled={disabled} aria-label={label} aria-pressed={active} className={cn(active && "bg-muted text-foreground")} />
        }
      >
        {children}
      </TooltipTrigger>
      <TooltipContent>{label}</TooltipContent>
    </Tooltip>
  );
}

function useCopy(text: string) {
  const [copied, setCopied] = useState(false);
  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      toast.error("Could not copy to the clipboard.");
    }
  }
  return { copied, copy };
}

// ---------------------------------------------------------------------- user

export function UserMessage({
  message,
  canEdit,
  onEdit,
}: {
  message: ChatMessage;
  canEdit: boolean;
  onEdit: (id: string, content: string) => void;
}) {
  const { copied, copy } = useCopy(message.content);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(message.content);
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (editing) {
      ref.current?.focus();
      ref.current?.setSelectionRange(draft.length, draft.length);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [editing]);

  if (editing) {
    return (
      <div className="ml-auto w-full max-w-[85%] space-y-2 rounded-2xl border bg-card p-3">
        <Textarea ref={ref} value={draft} onChange={(e) => setDraft(e.target.value)} rows={3} className="resize-none border-0 bg-transparent p-1 shadow-none focus-visible:ring-0" aria-label="Edit your message" />
        <div className="flex justify-end gap-2">
          <Button variant="ghost" size="sm" onClick={() => { setEditing(false); setDraft(message.content); }}>
            Cancel
          </Button>
          <Button
            size="sm"
            disabled={!draft.trim() || draft.trim() === message.content}
            onClick={() => {
              setEditing(false);
              onEdit(message.id, draft.trim());
            }}
          >
            Save and resend
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div className="group/msg flex flex-col items-end gap-1">
      <div className="max-w-[85%] rounded-2xl bg-muted px-4 py-2.5 text-[0.9375rem] leading-relaxed whitespace-pre-wrap [overflow-wrap:anywhere]">{message.content}</div>
      <div className="flex opacity-100 transition-opacity md:opacity-0 md:group-hover/msg:opacity-100 md:group-focus-within/msg:opacity-100">
        <IconAction label={copied ? "Copied" : "Copy message"} onClick={copy}>
          {copied ? <Check /> : <Copy />}
        </IconAction>
        {canEdit ? (
          <IconAction label="Edit and resend" onClick={() => setEditing(true)}>
            <Pencil />
          </IconAction>
        ) : null}
      </div>
    </div>
  );
}

// ----------------------------------------------------------------- assistant

export function AssistantMessage({
  message,
  status,
  isLast,
  busy,
  onRegenerate,
  onOpenSources,
}: {
  message: ChatMessage;
  status?: string;
  isLast: boolean;
  busy: boolean;
  onRegenerate: () => void;
  onOpenSources: (focus?: { document: string; page: string | number }) => void;
}) {
  const { preferences } = useUser();
  const { copied, copy } = useCopy(message.content);
  const [feedback, setFeedback] = useState(message.feedback ?? null);
  const [seen, setSeen] = useState({ id: message.id, feedback: message.feedback ?? null });
  if (seen.id !== message.id || seen.feedback !== (message.feedback ?? null)) {
    // The saved value changed under us (e.g. after a reload): follow it.
    setSeen({ id: message.id, feedback: message.feedback ?? null });
    setFeedback(message.feedback ?? null);
  }

  const meta = message.metadata;
  const citations = meta?.citations ?? [];
  const supported = meta?.verification?.supported;
  const complete = meta?.verification?.complete;
  const confidence = typeof meta?.confidence === "number" ? meta.confidence : null;
  const persisted = !message.id.startsWith("tmp-");

  async function rate(rating: "UP" | "DOWN") {
    const next = feedback === rating ? null : rating;
    const previous = feedback;
    setFeedback(next);
    try {
      await api(`/api/messages/${message.id}/feedback`, { method: "PUT", json: { rating: next } });
      if (next) toast.success("Thanks for the feedback.");
    } catch (error) {
      setFeedback(previous);
      toast.error(error instanceof ApiError ? error.message : "Could not save your feedback.");
    }
  }

  return (
    <div className="flex gap-3">
      <LogoMark className="mt-0.5 size-7 shrink-0" />

      <div className="min-w-0 flex-1">
        {message.content ? (
          <Markdown content={message.content} />
        ) : message.streaming ? (
          <div className="flex items-center gap-2 py-1 text-sm text-muted-foreground" role="status" aria-live="polite">
            <span className="flex gap-1" aria-hidden>
              <span className="size-1.5 animate-bounce rounded-full bg-current [animation-delay:-0.3s]" />
              <span className="size-1.5 animate-bounce rounded-full bg-current [animation-delay:-0.15s]" />
              <span className="size-1.5 animate-bounce rounded-full bg-current" />
            </span>
            {status || "Thinking…"}
          </div>
        ) : null}

        {message.streaming && message.content && preferences.showSteps && status ? (
          <p className="mt-2 text-xs text-muted-foreground" role="status" aria-live="polite">
            {status}
          </p>
        ) : null}

        {message.error ? (
          <div role="alert" className="mt-3 flex items-start gap-2 rounded-xl border border-destructive/30 bg-destructive/5 px-3 py-2.5 text-sm text-destructive">
            <AlertTriangle className="mt-0.5 size-4 shrink-0" />
            <div className="min-w-0 flex-1">
              <p>{message.error}</p>
              {isLast && !busy ? (
                <button onClick={onRegenerate} className="mt-1 underline underline-offset-4">
                  Try again
                </button>
              ) : null}
            </div>
          </div>
        ) : null}

        {meta?.stopped ? (
          <p className="mt-2 flex items-center gap-1.5 text-xs text-muted-foreground">
            <Square className="size-3" /> Response stopped
          </p>
        ) : null}

        {!message.streaming && (citations.length > 0 || (preferences.showConfidence && (supported != null || confidence != null))) ? (
          <div className="mt-4 flex flex-wrap items-center gap-2">
            {preferences.showSources
              ? citations.slice(0, 6).map((c, index) => (
                  <button
                    key={index}
                    onClick={() => onOpenSources({ document: c.document, page: c.page })}
                    className="inline-flex max-w-full items-center gap-1.5 rounded-full border bg-card px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:border-primary/50 hover:text-foreground"
                    title={`${c.document}, page ${c.page}`}
                  >
                    <FileText className="size-3 shrink-0" />
                    <span className="truncate">p. {c.page}</span>
                  </button>
                ))
              : null}
            {preferences.showSources && citations.length > 0 ? (
              <button onClick={() => onOpenSources()} className="text-xs text-primary underline-offset-4 hover:underline">
                View sources
              </button>
            ) : null}

            {preferences.showConfidence && (supported != null || confidence != null) ? (
              <span
                className={cn(
                  "ml-auto inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs",
                  supported === false || complete === false
                    ? "bg-amber-500/10 text-amber-700 dark:text-amber-400"
                    : "bg-emerald-500/10 text-emerald-700 dark:text-emerald-400",
                )}
                title="Whether the answer is supported by evidence and answers all requested parts"
              >
                {supported === false || complete === false
                  ? <ShieldAlert className="size-3.5" />
                  : <ShieldCheck className="size-3.5" />}
                {complete === false
                  ? "Incomplete"
                  : supported === false
                    ? "Not fully verified"
                    : "Verified"}
                {confidence != null ? ` · ${Math.round(confidence * 100)}%` : ""}
              </span>
            ) : null}
          </div>
        ) : null}

        {!message.streaming && message.content ? (
          <div className="-ml-2 mt-2 flex items-center">
            <IconAction label={copied ? "Copied" : "Copy answer"} onClick={copy}>
              {copied ? <Check /> : <Copy />}
            </IconAction>
            {isLast ? (
              <IconAction label="Regenerate response" onClick={onRegenerate} disabled={busy}>
                <RefreshCw />
              </IconAction>
            ) : null}
            {persisted ? (
              <>
                <IconAction label="Good response" onClick={() => rate("UP")} active={feedback === "UP"}>
                  <ThumbsUp />
                </IconAction>
                <IconAction label="Bad response" onClick={() => rate("DOWN")} active={feedback === "DOWN"}>
                  <ThumbsDown />
                </IconAction>
              </>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}
