import {
  ArrowRight,
  BookOpenCheck,
  BrainCircuit,
  FileSearch,
  Gauge,
  Layers,
  Quote,
  ScanSearch,
  Scale,
  GraduationCap,
  Wrench,
  MessagesSquare,
  Upload,
  MessageSquareText,
  ShieldCheck,
  Archive,
} from "lucide-react";
import Link from "next/link";
import { Logo } from "@/components/brand/logo";
import { Pipeline } from "@/components/marketing/pipeline";
import { Reveal } from "@/components/marketing/reveal";
import { ThemeToggle } from "@/components/theme-toggle";
import { buttonVariants } from "@/components/ui/button";
import { getSessionUser } from "@/lib/session";
import { cn } from "@/lib/utils";

const features = [
  { icon: FileSearch, title: "Hybrid retrieval", text: "Dense embeddings and BM25 run side by side, are fused with Reciprocal Rank Fusion, and reranked by a cross-encoder so the right pages reach the model." },
  { icon: ScanSearch, title: "HyDE query expansion", text: "Short or vague questions are expanded into a hypothetical answer first, which finds passages a plain keyword match would miss." },
  { icon: Gauge, title: "Adaptive, budgeted reading", text: "If an answer is not confident enough, SnapRAG reads more evidence, up to a budget set by the type of question. Easy questions stay fast." },
  { icon: BrainCircuit, title: "Verified memory", text: "Old turns become compact snapshots. When they are needed again they are rebuilt and every sentence is checked against evidence before it is used." },
  { icon: Layers, title: "Context quality monitor", text: "A live score of grounding, headroom, coherence and contradiction decides when a conversation should be snapshotted, not a fixed timer." },
  { icon: Quote, title: "Cited answers", text: "Answers name the document and PDF page they rely on, and you can open the retrieved passages beside the answer." },
];

const steps = [
  { icon: Upload, title: "Upload a PDF", text: "Text is extracted (with OCR for scans), chunked, embedded and indexed." },
  { icon: MessageSquareText, title: "Ask in plain language", text: "Follow-ups understand what you asked earlier in the same conversation." },
  { icon: BookOpenCheck, title: "Get a cited answer", text: "Streamed live, with sources, a confidence score and a verification result." },
  { icon: Archive, title: "Keep going for hours", text: "Memory is compressed and verified, so long sessions stay accurate." },
];

const useCases = [
  { icon: Scale, title: "Legal and policy review", text: "Trace every answer to a clause and page, and return to earlier decisions weeks later." },
  { icon: GraduationCap, title: "Research and study", text: "Work through long papers and textbooks, with a conversation that remembers what you established." },
  { icon: Wrench, title: "Manuals and specifications", text: "Find the exact procedure or limit in hundreds of pages without losing the thread." },
  { icon: MessagesSquare, title: "Long-running analysis", text: "Keep facts, corrections and open questions consistent across a session that spans many turns." },
];

export default async function LandingPage() {
  const user = await getSessionUser();

  return (
    <div className="min-h-screen">
      {/* ------------------------------------------------------------ nav */}
      <header className="sticky top-0 z-40 border-b bg-background/80 backdrop-blur">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-5">
          <Logo />
          <nav className="hidden items-center gap-7 text-sm text-muted-foreground md:flex">
            <a href="#features" className="hover:text-foreground">Features</a>
            <a href="#how-it-works" className="hover:text-foreground">How it works</a>
            <a href="#architecture" className="hover:text-foreground">Architecture</a>
            <a href="#use-cases" className="hover:text-foreground">Use cases</a>
          </nav>
          <div className="flex items-center gap-2">
            <ThemeToggle />
            {user ? (
              <Link href="/chat" className={buttonVariants({ size: "lg" })}>Open app</Link>
            ) : (
              <>
                <Link href="/login" className={cn(buttonVariants({ variant: "ghost", size: "lg" }), "hidden sm:inline-flex")}>Log in</Link>
                <Link href="/signup" className={buttonVariants({ size: "lg" })}>Sign up</Link>
              </>
            )}
          </div>
        </div>
      </header>

      <main>
        {/* ----------------------------------------------------------- hero */}
        <section className="relative overflow-hidden">
          <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(55%_45%_at_50%_0%,color-mix(in_oklch,var(--primary)_13%,transparent),transparent)]" />
          <div className="relative mx-auto max-w-4xl px-5 pb-20 pt-20 text-center sm:pt-28">
            <p className="mx-auto inline-flex items-center gap-2 rounded-full border bg-background px-3 py-1 text-xs text-muted-foreground">
              <ShieldCheck className="size-3.5 text-primary" /> Every remembered fact is verified before it is used
            </p>
            <h1 className="mt-6 text-balance text-4xl font-semibold tracking-tight sm:text-6xl">
              Ask your documents.
              <br />
              <span className="text-primary">Keep the conversation accurate.</span>
            </h1>
            <p className="mx-auto mt-6 max-w-2xl text-pretty text-lg text-muted-foreground">
              SnapRAG answers questions about your PDFs with cited, verified evidence, and compresses long conversations into snapshots it can rebuild and check later, so hour three is as accurate as minute one.
            </p>
            <div className="mt-9 flex flex-col items-center justify-center gap-3 sm:flex-row">
              <Link href={user ? "/chat" : "/signup"} className={cn(buttonVariants({ size: "lg" }), "h-11 px-6 text-base")}>
                Get Started <ArrowRight />
              </Link>
              <a href="#features" className={cn(buttonVariants({ variant: "outline", size: "lg" }), "h-11 px-6 text-base")}>
                Explore Features
              </a>
            </div>
          </div>
        </section>

        {/* ------------------------------------------------------- features */}
        <section id="features" className="mx-auto max-w-6xl scroll-mt-20 px-5 py-20">
          <Reveal>
            <h2 className="text-3xl font-semibold tracking-tight">Built for answers you can check</h2>
            <p className="mt-3 max-w-2xl text-muted-foreground">A retrieval engine and a memory system designed together, with verification at every step.</p>
          </Reveal>
          <div className="mt-10 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {features.map((f, i) => (
              <Reveal key={f.title} delay={i * 0.04}>
                <div className="h-full rounded-2xl border bg-card p-6 transition-colors hover:border-primary/40">
                  <span className="flex size-10 items-center justify-center rounded-xl bg-primary/10 text-primary">
                    <f.icon className="size-5" />
                  </span>
                  <h3 className="mt-4 font-medium">{f.title}</h3>
                  <p className="mt-2 text-sm leading-relaxed text-muted-foreground">{f.text}</p>
                </div>
              </Reveal>
            ))}
          </div>
        </section>

        {/* ---------------------------------------------------- how it works */}
        <section id="how-it-works" className="scroll-mt-20 border-y bg-muted/30">
          <div className="mx-auto max-w-6xl px-5 py-20">
            <Reveal>
              <h2 className="text-3xl font-semibold tracking-tight">How it works</h2>
            </Reveal>
            <ol className="mt-10 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
              {steps.map((s, i) => (
                <Reveal key={s.title} delay={i * 0.06}>
                  <li className="relative list-none">
                    <div className="flex items-center gap-3">
                      <span className="flex size-10 items-center justify-center rounded-full bg-primary text-sm font-semibold text-primary-foreground">{i + 1}</span>
                      <s.icon className="size-5 text-muted-foreground" />
                    </div>
                    <h3 className="mt-4 font-medium">{s.title}</h3>
                    <p className="mt-1.5 text-sm text-muted-foreground">{s.text}</p>
                  </li>
                </Reveal>
              ))}
            </ol>
          </div>
        </section>

        {/* --------------------------------------------------- architecture */}
        <section id="architecture" className="mx-auto max-w-6xl scroll-mt-20 px-5 py-20">
          <Reveal>
            <h2 className="text-3xl font-semibold tracking-tight">What happens to every question</h2>
            <p className="mt-3 max-w-2xl text-muted-foreground">
              Retrieval and memory recall run in parallel. The answer is streamed, then checked. Nothing a person did not say, and no page the document does not contain, is allowed to pass as fact.
            </p>
          </Reveal>
          <Reveal className="mt-10" delay={0.1}>
            <Pipeline />
          </Reveal>
          <Reveal className="mt-6" delay={0.15}>
            <p className="text-sm text-muted-foreground">
              Vector search runs on Qdrant, caching on Redis, and conversations and accounts on PostgreSQL. The research engine behind SnapRAG is described in the project paper.
            </p>
          </Reveal>
        </section>

        {/* -------------------------------------------------------- use cases */}
        <section id="use-cases" className="scroll-mt-20 border-t bg-muted/30">
          <div className="mx-auto max-w-6xl px-5 py-20">
            <Reveal>
              <h2 className="text-3xl font-semibold tracking-tight">Where it helps</h2>
            </Reveal>
            <div className="mt-10 grid gap-4 sm:grid-cols-2">
              {useCases.map((u, i) => (
                <Reveal key={u.title} delay={i * 0.05}>
                  <div className="flex h-full gap-4 rounded-2xl border bg-card p-6">
                    <u.icon className="mt-0.5 size-5 shrink-0 text-primary" />
                    <div>
                      <h3 className="font-medium">{u.title}</h3>
                      <p className="mt-1.5 text-sm text-muted-foreground">{u.text}</p>
                    </div>
                  </div>
                </Reveal>
              ))}
            </div>
          </div>
        </section>

        {/* -------------------------------------------------------------- cta */}
        <section className="mx-auto max-w-4xl px-5 py-24 text-center">
          <Reveal>
            <h2 className="text-3xl font-semibold tracking-tight sm:text-4xl">Start with one PDF.</h2>
            <p className="mt-3 text-muted-foreground">Create an account, upload a document, and ask your first question.</p>
            <div className="mt-8 flex justify-center">
              <Link href={user ? "/chat" : "/signup"} className={cn(buttonVariants({ size: "lg" }), "h-11 px-6 text-base")}>
                Get Started <ArrowRight />
              </Link>
            </div>
          </Reveal>
        </section>
      </main>

      {/* ----------------------------------------------------------- footer */}
      <footer className="border-t">
        <div className="mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 px-5 py-8 text-sm text-muted-foreground sm:flex-row">
          <Logo textClassName="text-base" />
          <p>Verified reconstruction of snapshot memory for long-conversation document QA.</p>
          <div className="flex gap-5">
            <Link href="/login" className="hover:text-foreground">Log in</Link>
            <Link href="/signup" className="hover:text-foreground">Sign up</Link>
          </div>
        </div>
      </footer>
    </div>
  );
}
