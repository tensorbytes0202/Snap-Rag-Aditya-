"use client";

import { ArrowUp, FileText, Loader2, Paperclip, Square, X } from "lucide-react";
import Link from "next/link";
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { toast } from "sonner";
import { useUser } from "@/components/app/app-context";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { formatBytes } from "@/lib/format";
import { api, ApiError, type DocumentItem } from "@/services/api-client";

export type ComposerHandle = { focus: () => void; setValue: (value: string) => void };

type Attachment = { name: string; size: number; status: "uploading" | "failed"; error?: string };

/**
 * The message box: auto-growing textarea, document picker, PDF attachment and
 * the send/stop button. Enter sends (Shift+Enter adds a line) unless the user
 * turned that off in Settings, in which case Ctrl/Cmd+Enter sends.
 */
export const Composer = forwardRef<
  ComposerHandle,
  {
    documents: DocumentItem[];
    documentName: string | null;
    onDocumentChange: (name: string) => void;
    onDocumentUploaded: () => Promise<void> | void;
    streaming: boolean;
    onSend: (text: string) => void;
    onStop: () => void;
    docsLoading: boolean;
  }
>(function Composer({ documents, documentName, onDocumentChange, onDocumentUploaded, streaming, onSend, onStop, docsLoading }, ref) {
  const { preferences } = useUser();
  const [value, setValue] = useState("");
  const [attachment, setAttachment] = useState<Attachment | null>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  useImperativeHandle(ref, () => ({
    focus: () => textarea.current?.focus(),
    setValue: (v: string) => {
      setValue(v);
      requestAnimationFrame(() => textarea.current?.focus());
    },
  }));

  // Grow with the text, up to about eight lines.
  useEffect(() => {
    const el = textarea.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 200) + "px";
  }, [value]);

  const indexed = documents.filter((d) => d.processingStatus === "INDEXED");
  const hasDocument = Boolean(documentName && indexed.some((d) => d.filename === documentName));
  const uploading = attachment?.status === "uploading";
  const canSend = value.trim().length > 0 && !streaming && !uploading && hasDocument;

  function submit() {
    if (!canSend) return;
    onSend(value.trim());
    setValue("");
  }

  function onKeyDown(event: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) return;
    const modifier = event.ctrlKey || event.metaKey;
    if (preferences.sendOnEnter ? !event.shiftKey : modifier) {
      event.preventDefault();
      submit();
    }
  }

  async function upload(file: File) {
    if (!file.name.toLowerCase().endsWith(".pdf") || (file.type && file.type !== "application/pdf")) {
      toast.error("Only PDF files are supported.");
      return;
    }
    if (file.size > 50 * 1024 * 1024) {
      toast.error("That file is larger than 50 MB.");
      return;
    }
    setAttachment({ name: file.name, size: file.size, status: "uploading" });
    try {
      const form = new FormData();
      form.append("file", file);
      const { document } = await api<{ document: { filename: string } }>("/api/documents", { method: "POST", body: form });
      await onDocumentUploaded();
      onDocumentChange(document.filename);
      setAttachment(null);
      toast.success(`${document.filename} is ready.`);
    } catch (error) {
      const message = error instanceof ApiError ? error.message : "The upload failed.";
      setAttachment({ name: file.name, size: file.size, status: "failed", error: message });
      toast.error(message);
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-4 pb-4">
      {attachment ? (
        <div className="mb-2 flex items-center gap-3 rounded-xl border bg-card px-3 py-2 text-sm" role="status">
          <FileText className="size-4 shrink-0 text-muted-foreground" />
          <div className="min-w-0 flex-1">
            <p className="truncate font-medium">{attachment.name}</p>
            <p className={attachment.status === "failed" ? "text-xs text-destructive" : "text-xs text-muted-foreground"}>
              {attachment.status === "uploading" ? `${formatBytes(attachment.size)} · Uploading and indexing… this can take a minute` : attachment.error}
            </p>
          </div>
          {attachment.status === "uploading" ? (
            <Loader2 className="size-4 animate-spin text-muted-foreground" />
          ) : (
            <Button variant="ghost" size="icon-xs" onClick={() => setAttachment(null)} aria-label="Clear attachment">
              <X />
            </Button>
          )}
        </div>
      ) : null}

      <div className="rounded-2xl border bg-card shadow-sm transition-shadow focus-within:shadow-md focus-within:ring-2 focus-within:ring-ring/30">
        <textarea
          ref={textarea}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={onKeyDown}
          rows={1}
          maxLength={8000}
          placeholder={hasDocument ? "Ask about your document…" : docsLoading ? "Loading your documents…" : "Upload a PDF to start asking questions"}
          aria-label="Message"
          className="block max-h-[200px] w-full resize-none bg-transparent px-4 pt-3.5 pb-2 text-[0.9375rem] outline-none placeholder:text-muted-foreground"
        />

        <div className="flex items-center gap-2 px-2.5 pb-2.5">
          <input
            ref={fileInput}
            type="file"
            accept="application/pdf,.pdf"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              e.target.value = "";
              if (file) void upload(file);
            }}
          />
          <Tooltip>
            <TooltipTrigger
              render={<Button variant="ghost" size="icon-sm" onClick={() => fileInput.current?.click()} disabled={uploading || streaming} aria-label="Attach a PDF" />}
            >
              <Paperclip />
            </TooltipTrigger>
            <TooltipContent>Attach a PDF (it is added to your Library)</TooltipContent>
          </Tooltip>

          {indexed.length > 0 ? (
            <label className="flex min-w-0 items-center gap-1.5 text-xs text-muted-foreground">
              <FileText className="size-3.5 shrink-0" />
              <span className="sr-only">Document to ask about</span>
              <select
                value={documentName ?? ""}
                onChange={(e) => onDocumentChange(e.target.value)}
                disabled={streaming}
                className="max-w-[12rem] truncate rounded-md border-0 bg-transparent py-1 pr-1 text-xs text-foreground outline-none hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring/40 sm:max-w-xs"
              >
                {!hasDocument ? <option value="">Choose a document</option> : null}
                {indexed.map((d) => (
                  <option key={d.id} value={d.filename}>
                    {d.filename}
                  </option>
                ))}
              </select>
            </label>
          ) : !docsLoading ? (
            <Link href="/library" className="text-xs text-primary underline-offset-4 hover:underline">
              Open Library
            </Link>
          ) : null}

          <div className="ml-auto">
            {streaming ? (
              <Tooltip>
                <TooltipTrigger render={<Button onClick={onStop} size="icon-sm" className="rounded-full" aria-label="Stop generating" />}>
                  <Square className="fill-current" />
                </TooltipTrigger>
                <TooltipContent>Stop (Esc)</TooltipContent>
              </Tooltip>
            ) : (
              <Button onClick={submit} size="icon-sm" className="rounded-full" disabled={!canSend} aria-label="Send message">
                <ArrowUp />
              </Button>
            )}
          </div>
        </div>
      </div>

      <p className="mt-2 text-center text-xs text-muted-foreground">
        {preferences.sendOnEnter ? "Enter to send · Shift+Enter for a new line" : "Ctrl+Enter to send"} · Esc to stop · Answers are checked against your document but can still be wrong.
      </p>
    </div>
  );
});
