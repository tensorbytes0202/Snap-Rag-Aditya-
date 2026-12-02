import Link from "next/link";
import { cn } from "@/lib/utils";

/** Stacked "snapshot" layers: the memory that gets compressed and verified. */
export function LogoMark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={cn("size-7", className)} aria-hidden="true">
      <rect width="32" height="32" rx="9" className="fill-primary" />
      <path d="M16 7 7 12l9 5 9-5-9-5Z" className="fill-primary-foreground" />
      <path d="m7 16.2 9 5 9-5" fill="none" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="stroke-primary-foreground opacity-80" />
      <path d="m7 20.4 9 5 9-5" fill="none" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="stroke-primary-foreground opacity-50" />
    </svg>
  );
}

export function Logo({ href = "/", className, textClassName }: { href?: string; className?: string; textClassName?: string }) {
  return (
    <Link href={href} className={cn("inline-flex items-center gap-2.5 font-semibold tracking-tight", className)}>
      <LogoMark />
      <span className={cn("text-lg", textClassName)}>SnapRAG</span>
    </Link>
  );
}
