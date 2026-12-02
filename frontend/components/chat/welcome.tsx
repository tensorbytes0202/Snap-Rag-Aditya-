"use client";

import { FileSearch, FolderOpen, ListChecks, Quote, Sparkles } from "lucide-react";
import Link from "next/link";
import { LogoMark } from "@/components/brand/logo";
import { buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";

const SUGGESTIONS = [
  { icon: Sparkles, text: "Summarize this document in a few paragraphs." },
  { icon: ListChecks, text: "List the main topics with the pages they appear on." },
  { icon: Quote, text: "What are the key requirements or obligations it states?" },
  { icon: FileSearch, text: "Which definitions or terms should I know before reading it?" },
];

export function Welcome({ name, hasDocument, loading, onPick }: { name: string; hasDocument: boolean; loading: boolean; onPick: (text: string) => void }) {
  const first = name.split(/\s+/)[0];

  return (
    <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center px-4 py-10 text-center">
      <LogoMark className="size-12" />
      <h1 className="mt-6 text-2xl font-semibold tracking-tight sm:text-3xl">Hello{first ? `, ${first}` : ""}. What would you like to know?</h1>
      <p className="mt-2 max-w-md text-sm text-muted-foreground">Ask about a document in your Library. Answers cite the pages they come from.</p>

      {!loading && !hasDocument ? (
        <div className="mt-8 rounded-2xl border border-dashed p-6">
          <p className="text-sm text-muted-foreground">You have no indexed documents yet. Upload a PDF to begin.</p>
          <Link href="/library" className={cn(buttonVariants(), "mt-4")}>
            <FolderOpen /> Go to Library
          </Link>
        </div>
      ) : (
        <ul className="mt-8 grid w-full gap-2 sm:grid-cols-2">
          {SUGGESTIONS.map(({ icon: Icon, text }) => (
            <li key={text}>
              <button
                onClick={() => onPick(text)}
                disabled={loading}
                className="flex h-full w-full items-start gap-3 rounded-xl border bg-card p-3.5 text-left text-sm transition-colors hover:border-primary/40 hover:bg-muted/50 disabled:opacity-50"
              >
                <Icon className="mt-0.5 size-4 shrink-0 text-primary" />
                <span>{text}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
