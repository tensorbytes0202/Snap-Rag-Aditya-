import { ArrowRight, BrainCircuit, CheckCheck, FileSearch, Layers, Sparkles } from "lucide-react";
import { cn } from "@/lib/utils";

type NodeProps = { icon: React.ComponentType<{ className?: string }>; title: string; text: string; accent?: boolean };

function Node({ icon: Icon, title, text, accent }: NodeProps) {
  return (
    <div className={cn("rounded-2xl border bg-card p-4 shadow-sm", accent && "border-primary/40 bg-primary/5")}>
      <div className="flex items-center gap-2.5">
        <span className={cn("flex size-8 items-center justify-center rounded-lg bg-muted", accent && "bg-primary text-primary-foreground")}>
          <Icon className="size-4" />
        </span>
        <p className="text-sm font-medium">{title}</p>
      </div>
      <p className="mt-2 text-xs leading-relaxed text-muted-foreground">{text}</p>
    </div>
  );
}

/** The path a question takes, drawn with real component names from the engine. */
export function Pipeline() {
  return (
    <div className="rounded-3xl border bg-muted/30 p-4 sm:p-6">
      <div className="grid gap-3 lg:grid-cols-[1fr_auto_1fr_auto_1fr_auto_1fr] lg:items-stretch">
        <div className="space-y-3">
          <Node icon={FileSearch} title="Hybrid retrieval" text="Dense vectors and BM25 keyword search, merged with Reciprocal Rank Fusion, then reranked by a cross-encoder." />
          <Node icon={BrainCircuit} title="Memory recall" text="Relevant snapshots are rebuilt and verified against the chat record and document pages." />
        </div>
        <ArrowRight className="hidden size-5 self-center text-muted-foreground lg:block" aria-hidden />
        <div className="flex">
          <Node icon={Sparkles} title="Answer" text="Streamed from the evidence, with the pages it cites." accent />
        </div>
        <ArrowRight className="hidden size-5 self-center text-muted-foreground lg:block" aria-hidden />
        <div className="flex">
          <Node icon={CheckCheck} title="Verify and gate" text="Claims are checked. Low confidence triggers extra reading within a budget (AB-RAG)." />
        </div>
        <ArrowRight className="hidden size-5 self-center text-muted-foreground lg:block" aria-hidden />
        <div className="flex">
          <Node icon={Layers} title="Snapshot" text="When context quality drops, older turns are compressed into hash-chained snapshots." />
        </div>
      </div>
    </div>
  );
}
