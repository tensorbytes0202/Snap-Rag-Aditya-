import Link from "next/link";
import { Logo } from "@/components/brand/logo";
import { ThemeToggle } from "@/components/theme-toggle";

export function AuthShell({
  title,
  subtitle,
  children,
  footer,
}: {
  title: string;
  subtitle?: string;
  children: React.ReactNode;
  footer?: React.ReactNode;
}) {
  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      <div className="flex flex-col px-6 py-6 sm:px-10">
        <div className="flex items-center justify-between">
          <Logo />
          <ThemeToggle />
        </div>

        <div className="mx-auto flex w-full max-w-sm flex-1 flex-col justify-center py-12">
          <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
          {subtitle ? <p className="mt-1.5 text-sm text-muted-foreground">{subtitle}</p> : null}
          <div className="mt-8">{children}</div>
          {footer ? <div className="mt-6 text-center text-sm text-muted-foreground">{footer}</div> : null}
        </div>

        <p className="text-center text-xs text-muted-foreground">
          <Link href="/" className="hover:underline">
            ← Back to home
          </Link>
        </p>
      </div>

      <aside className="relative hidden overflow-hidden border-l bg-muted/40 lg:block">
        <div className="absolute inset-0 bg-[radial-gradient(60%_50%_at_50%_0%,color-mix(in_oklch,var(--primary)_14%,transparent),transparent)]" />
        <div className="relative flex h-full flex-col justify-center px-14">
          <p className="text-3xl font-semibold leading-snug tracking-tight">
            Answers you can check.
            <br />
            Memory you can trust.
          </p>
          <ul className="mt-8 space-y-4 text-sm text-muted-foreground">
            <li>
              <span className="font-medium text-foreground">Cited from your PDFs.</span> Every answer points to the pages it came from.
            </li>
            <li>
              <span className="font-medium text-foreground">Verified recall.</span> Older turns are rebuilt from snapshots and checked against evidence before they are reused.
            </li>
            <li>
              <span className="font-medium text-foreground">Yours alone.</span> Documents and conversations are private to your account.
            </li>
          </ul>
        </div>
      </aside>
    </div>
  );
}
