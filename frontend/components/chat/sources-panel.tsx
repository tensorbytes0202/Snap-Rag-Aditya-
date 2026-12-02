"use client";

import { FileText } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import type { AnswerMetadata } from "@/services/api-client";

const fmt = (value: number | null | undefined) => (typeof value === "number" ? value.toFixed(2) : null);

/**
 * The evidence behind one answer, exactly as the retriever returned it:
 * document, page, passage text and whichever scores exist. When only page
 * references are available (older answers), those are listed on their own.
 */
export function SourcesPanel({
  open,
  onOpenChange,
  metadata,
  focus,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  metadata: AnswerMetadata | null | undefined;
  focus?: { document: string; page: string | number } | null;
}) {
  const sources = metadata?.sources ?? [];
  const citations = metadata?.citations ?? [];

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="w-full gap-0 sm:max-w-lg">
        <SheetHeader className="border-b">
          <SheetTitle>Sources</SheetTitle>
          <SheetDescription>Passages retrieved for this answer, best match first.</SheetDescription>
        </SheetHeader>

        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-4">
          {sources.length > 0
            ? sources.map((source, index) => {
                const isFocus = focus && source.document === focus.document && String(source.page) === String(focus.page);
                const rerank = fmt(source.rerank_score);
                const vector = fmt(source.vector_score);
                const bm25 = fmt(source.bm25_score);
                return (
                  <article
                    key={index}
                    className={`rounded-xl border p-4 ${isFocus ? "border-primary/60 bg-primary/5" : "bg-card"}`}
                  >
                    <header className="flex items-center gap-2">
                      <FileText className="size-4 shrink-0 text-muted-foreground" />
                      <p className="min-w-0 flex-1 truncate text-sm font-medium" title={source.document ?? undefined}>
                        {source.document}
                      </p>
                      <Badge variant="secondary">p. {source.page}</Badge>
                    </header>
                    <p className="mt-3 text-sm leading-relaxed whitespace-pre-wrap text-muted-foreground">{source.text}</p>
                    {rerank || vector || bm25 ? (
                      <dl className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
                        {rerank ? (
                          <div className="flex gap-1">
                            <dt>Relevance</dt>
                            <dd className="font-medium text-foreground">{rerank}</dd>
                          </div>
                        ) : null}
                        {vector ? (
                          <div className="flex gap-1">
                            <dt>Semantic</dt>
                            <dd className="font-medium text-foreground">{vector}</dd>
                          </div>
                        ) : null}
                        {bm25 ? (
                          <div className="flex gap-1">
                            <dt>Keyword</dt>
                            <dd className="font-medium text-foreground">{bm25}</dd>
                          </div>
                        ) : null}
                      </dl>
                    ) : null}
                  </article>
                );
              })
            : citations.length > 0
              ? citations.map((citation, index) => (
                  <div key={index} className="flex items-center gap-2 rounded-xl border bg-card p-4">
                    <FileText className="size-4 shrink-0 text-muted-foreground" />
                    <p className="min-w-0 flex-1 truncate text-sm font-medium">{citation.document}</p>
                    <Badge variant="secondary">p. {citation.page}</Badge>
                  </div>
                ))
              : (
                  <p className="py-10 text-center text-sm text-muted-foreground">No source passages were recorded for this answer.</p>
                )}
        </div>
      </SheetContent>
    </Sheet>
  );
}
