"use client";

import { AlertCircle, CheckCircle2, Eye, FileText, Loader2, MessageSquare, Search, Trash2, UploadCloud } from "lucide-react";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { toast } from "sonner";
import { ConfirmDialog } from "@/components/app/conversation-dialogs";
import { EmptyState, ErrorState, PageHeader } from "@/components/page-header";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Skeleton } from "@/components/ui/skeleton";
import { formatBytes, formatDate } from "@/lib/format";
import { cn } from "@/lib/utils";
import { api, ApiError, type DocumentItem } from "@/services/api-client";

type Pending = { key: string; name: string; size: number; error?: string };

function StatusBadge({ doc }: { doc: DocumentItem }) {
  if (doc.processingStatus === "INDEXED")
    return (
      <Badge variant="secondary" className="gap-1 text-emerald-700 dark:text-emerald-400">
        <CheckCircle2 className="size-3" /> Indexed
      </Badge>
    );
  if (doc.processingStatus === "PROCESSING")
    return (
      <Badge variant="secondary" className="gap-1">
        <Loader2 className="size-3 animate-spin" /> Processing
      </Badge>
    );
  return (
    <Badge variant="destructive" className="gap-1">
      <AlertCircle className="size-3" /> Failed
    </Badge>
  );
}

export function LibraryView() {
  const [docs, setDocs] = useState<DocumentItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [serviceDown, setServiceDown] = useState(false);
  const [query, setQuery] = useState("");
  const [pending, setPending] = useState<Pending[]>([]);
  const [dragging, setDragging] = useState(false);
  const [preview, setPreview] = useState<DocumentItem | null>(null);
  const [toDelete, setToDelete] = useState<DocumentItem | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const router = useRouter();

  const load = useCallback(async () => {
    try {
      const data = await api<{ documents: DocumentItem[]; serviceAvailable: boolean }>("/api/documents");
      setDocs(data.documents);
      setServiceDown(!data.serviceAvailable);
      setError(null);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not load your documents.");
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  // Reload while something is still indexing (e.g. after a page refresh).
  const processing = docs?.some((d) => d.processingStatus === "PROCESSING") ?? false;
  useEffect(() => {
    if (!processing || pending.length > 0) return;
    const t = setInterval(() => void load(), 5000);
    return () => clearInterval(t);
  }, [processing, pending.length, load]);

  async function uploadFiles(files: File[]) {
    for (const file of files) {
      if (!file.name.toLowerCase().endsWith(".pdf") || (file.type && file.type !== "application/pdf")) {
        toast.error(`${file.name}: only PDF files are supported.`);
        continue;
      }
      if (file.size > 50 * 1024 * 1024) {
        toast.error(`${file.name}: files can be up to 50 MB.`);
        continue;
      }

      const key = `${file.name}-${Date.now()}`;
      setPending((p) => [...p, { key, name: file.name, size: file.size }]);
      try {
        const form = new FormData();
        form.append("file", file);
        await api("/api/documents", { method: "POST", body: form });
        setPending((p) => p.filter((x) => x.key !== key));
        toast.success(`${file.name} is indexed and ready.`);
      } catch (e) {
        const message = e instanceof ApiError ? e.message : "The upload failed.";
        setPending((p) => p.map((x) => (x.key === key ? { ...x, error: message } : x)));
        toast.error(`${file.name}: ${message}`);
      }
      await load();
    }
  }

  async function remove(doc: DocumentItem) {
    try {
      await api(`/api/documents/${doc.id}`, { method: "DELETE" });
      setDocs((d) => d && d.filter((x) => x.id !== doc.id));
      toast.success("Document deleted");
    } catch (e) {
      toast.error(e instanceof ApiError ? e.message : "Could not delete the document.");
    }
  }

  const visible = docs?.filter((d) => d.filename.toLowerCase().includes(query.trim().toLowerCase())) ?? [];

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto max-w-5xl space-y-6 px-4 py-8 sm:px-6">
        <PageHeader title="Library" description="Your PDFs. Each is extracted, chunked, embedded and indexed so you can ask questions about it." />

        {serviceDown ? (
          <div role="status" className="rounded-xl border border-amber-500/30 bg-amber-500/5 px-4 py-3 text-sm">
            The AI service is not reachable, so indexing status may be out of date.
          </div>
        ) : null}

        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            void uploadFiles([...e.dataTransfer.files]);
          }}
          className={cn("rounded-2xl border-2 border-dashed p-8 text-center transition-colors", dragging ? "border-primary bg-primary/5" : "border-border")}
        >
          <input
            ref={input}
            type="file"
            accept="application/pdf,.pdf"
            multiple
            hidden
            onChange={(e) => {
              const files = [...(e.target.files ?? [])];
              e.target.value = "";
              void uploadFiles(files);
            }}
          />
          <UploadCloud className="mx-auto size-8 text-muted-foreground" />
          <p className="mt-3 font-medium">Drag and drop PDFs here</p>
          <p className="mt-1 text-sm text-muted-foreground">or choose files. Up to 50 MB each. Scanned pages are read with OCR.</p>
          <Button className="mt-4" variant="outline" onClick={() => input.current?.click()}>
            Choose PDFs
          </Button>
        </div>

        {pending.length > 0 ? (
          <ul className="space-y-2" aria-label="Uploads in progress">
            {pending.map((p) => (
              <li key={p.key} className="flex items-center gap-3 rounded-xl border bg-card px-4 py-3 text-sm" role="status">
                <FileText className="size-4 shrink-0 text-muted-foreground" />
                <div className="min-w-0 flex-1">
                  <p className="truncate font-medium">{p.name}</p>
                  <p className={cn("text-xs", p.error ? "text-destructive" : "text-muted-foreground")}>
                    {p.error ?? `${formatBytes(p.size)} · Uploading and indexing. Large files can take a few minutes.`}
                  </p>
                </div>
                {p.error ? (
                  <Button variant="ghost" size="sm" onClick={() => setPending((x) => x.filter((i) => i.key !== p.key))}>
                    Dismiss
                  </Button>
                ) : (
                  <Loader2 className="size-4 animate-spin text-muted-foreground" />
                )}
              </li>
            ))}
          </ul>
        ) : null}

        <div className="relative max-w-sm">
          <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search documents" aria-label="Search documents" className="h-9 pl-9" />
        </div>

        {error ? (
          <ErrorState message={error} onRetry={() => void load()} />
        ) : docs === null ? (
          <div className="space-y-2">
            {Array.from({ length: 3 }).map((_, i) => (
              <Skeleton key={i} className="h-[72px] w-full rounded-xl" />
            ))}
          </div>
        ) : docs.length === 0 ? (
          <EmptyState icon={FileText} title="No documents yet" description="Upload your first PDF above to start asking questions." />
        ) : visible.length === 0 ? (
          <EmptyState icon={Search} title="No matches" description={`No document name contains “${query}”.`} />
        ) : (
          <ul className="space-y-2">
            {visible.map((doc) => (
              <li key={doc.id} className="flex flex-col gap-3 rounded-xl border bg-card p-4 sm:flex-row sm:items-center">
                <div className="flex min-w-0 flex-1 items-start gap-3">
                  <span className="mt-0.5 flex size-9 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
                    <FileText className="size-4" />
                  </span>
                  <div className="min-w-0">
                    <p className="truncate font-medium" title={doc.filename}>
                      {doc.filename}
                    </p>
                    <p className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-muted-foreground">
                      <StatusBadge doc={doc} />
                      <span>{formatBytes(doc.fileSize)}</span>
                      {doc.pages ? <span>· {doc.pages} pages</span> : null}
                      {doc.chunks ? <span>· {doc.chunks} chunks</span> : null}
                      <span>· Uploaded {formatDate(doc.createdAt)}</span>
                    </p>
                    {doc.processingStatus === "FAILED" && doc.errorMessage ? <p className="mt-1 text-xs text-destructive">{doc.errorMessage}</p> : null}
                  </div>
                </div>

                <div className="flex shrink-0 items-center gap-1">
                  {doc.processingStatus === "INDEXED" ? (
                    <>
                      <Button variant="outline" size="sm" onClick={() => router.push(`/chat?n=${Date.now()}&doc=${encodeURIComponent(doc.filename)}`)}>
                        <MessageSquare /> Ask
                      </Button>
                      <Button variant="ghost" size="sm" onClick={() => setPreview(doc)}>
                        <Eye /> Preview
                      </Button>
                    </>
                  ) : null}
                  <Button variant="ghost" size="icon-sm" onClick={() => setToDelete(doc)} aria-label={`Delete ${doc.filename}`}>
                    <Trash2 />
                  </Button>
                </div>
              </li>
            ))}
          </ul>
        )}
      </div>

      <Dialog open={preview !== null} onOpenChange={(open) => !open && setPreview(null)}>
        <DialogContent className="flex h-[88dvh] max-w-[calc(100%-2rem)] flex-col gap-3 sm:max-w-4xl">
          <DialogHeader>
            <DialogTitle className="truncate pr-8">{preview?.filename}</DialogTitle>
          </DialogHeader>
          {preview ? <iframe title={`Preview of ${preview.filename}`} src={`/api/documents/${preview.id}/file`} className="min-h-0 w-full flex-1 rounded-lg border bg-muted" /> : null}
        </DialogContent>
      </Dialog>

      <ConfirmDialog
        open={toDelete !== null}
        onOpenChange={(open) => !open && setToDelete(null)}
        title="Delete this document?"
        description={`“${toDelete?.filename}” is removed from your library and its search index. Conversations about it stay, but you cannot ask new questions about it.`}
        confirmLabel="Delete"
        onConfirm={async () => {
          if (toDelete) await remove(toDelete);
          setToDelete(null);
        }}
      />
    </div>
  );
}
