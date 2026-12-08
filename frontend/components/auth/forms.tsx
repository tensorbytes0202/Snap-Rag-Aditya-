"use client";

import { Loader2 } from "lucide-react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { forgotSchema, loginSchema, resetSchema, signupSchema } from "@/lib/validators";
import { api, ApiError } from "@/services/api-client";

function Field({
  id,
  label,
  error,
  hint,
  action,
  ...props
}: React.ComponentProps<typeof Input> & { id: string; label: string; error?: string; hint?: string; action?: React.ReactNode }) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <Label htmlFor={id}>{label}</Label>
        {action}
      </div>
      <Input id={id} name={id} aria-invalid={Boolean(error)} aria-describedby={error ? `${id}-error` : undefined} className="h-10" {...props} />
      {error ? (
        <p id={`${id}-error`} className="text-xs text-destructive">
          {error}
        </p>
      ) : hint ? (
        <p className="text-xs text-muted-foreground">{hint}</p>
      ) : null}
    </div>
  );
}

function Submit({ pending, children }: { pending: boolean; children: React.ReactNode }) {
  return (
    <Button type="submit" size="lg" className="h-10 w-full" disabled={pending}>
      {pending ? <Loader2 className="animate-spin" /> : null}
      {children}
    </Button>
  );
}

/** Only allow same-site paths as the post-login destination. */
function safeNext(value: string | null): string {
  return value && value.startsWith("/") && !value.startsWith("//") ? value : "/chat";
}

export function LoginForm() {
  const router = useRouter();
  const next = safeNext(useSearchParams().get("next"));
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState("");
  const [pending, setPending] = useState(false);

  async function onSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(event.currentTarget)) as Record<string, string>;
    const parsed = loginSchema.safeParse(data);
    if (!parsed.success) {
      setErrors(Object.fromEntries(parsed.error.issues.map((i) => [String(i.path[0]), i.message])));
      return;
    }
    setErrors({});
    setFormError("");
    setPending(true);
    try {
      await api("/api/auth/login", { method: "POST", json: parsed.data });
      router.replace(next);
      router.refresh();
    } catch (error) {
      setFormError(error instanceof ApiError ? error.message : "Could not sign in.");
      setPending(false);
    }
  }

  return (
    <form method="post" onSubmit={onSubmit} className="space-y-4" noValidate>
      <Field id="email" label="Email" type="email" autoComplete="email" placeholder="you@example.com" error={errors.email} autoFocus />
      <Field
        id="password"
        label="Password"
        type="password"
        autoComplete="current-password"
        error={errors.password}
        action={
          <Link href="/forgot-password" className="text-xs text-muted-foreground hover:text-foreground hover:underline">
            Forgot password?
          </Link>
        }
      />
      {formError ? (
        <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive">
          {formError}
        </p>
      ) : null}
      <Submit pending={pending}>Sign in</Submit>
    </form>
  );
}

export function SignupForm() {
  const router = useRouter();
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [formError, setFormError] = useState("");
  const [pending, setPending] = useState(false);

  async function onSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(event.currentTarget)) as Record<string, string>;
    const parsed = signupSchema.safeParse(data);
    if (!parsed.success) {
      setErrors(Object.fromEntries(parsed.error.issues.map((i) => [String(i.path[0]), i.message])));
      return;
    }
    setErrors({});
    setFormError("");
    setPending(true);
    try {
      await api("/api/auth/signup", { method: "POST", json: parsed.data });
      toast.success("Welcome to SnapRAG!");
      router.replace("/library");
      router.refresh();
    } catch (error) {
      setFormError(error instanceof ApiError ? error.message : "Could not create your account.");
      setPending(false);
    }
  }

  return (
    <form method="post" onSubmit={onSubmit} className="space-y-4" noValidate>
      <Field id="name" label="Name" autoComplete="name" placeholder="Ada Lovelace" error={errors.name} autoFocus />
      <Field id="email" label="Email" type="email" autoComplete="email" placeholder="you@example.com" error={errors.email} />
      <Field id="password" label="Password" type="password" autoComplete="new-password" hint="At least 8 characters, with letters and a number." error={errors.password} />
      {formError ? (
        <p role="alert" className="rounded-lg border border-destructive/30 bg-destructive/5 px-3 py-2 text-sm text-destructive">
          {formError}
        </p>
      ) : null}
      <Submit pending={pending}>Create account</Submit>
    </form>
  );
}

export function ForgotForm() {
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [sent, setSent] = useState<{ devResetLink?: string } | null>(null);

  async function onSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const parsed = forgotSchema.safeParse(Object.fromEntries(new FormData(event.currentTarget)));
    if (!parsed.success) {
      setError(parsed.error.issues[0].message);
      return;
    }
    setError("");
    setPending(true);
    try {
      setSent(await api("/api/auth/forgot", { method: "POST", json: parsed.data }));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not send the request.");
    } finally {
      setPending(false);
    }
  }

  if (sent) {
    return (
      <div className="space-y-4 text-sm">
        <p className="rounded-lg border bg-muted/50 px-4 py-3">If an account exists for that email, a reset link has been created.</p>
        {sent.devResetLink ? (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 px-4 py-3">
            <p className="font-medium">Email delivery is not set up in this environment.</p>
            <p className="mt-1 text-muted-foreground">Since this is a development build, use the link directly:</p>
            <Link href={sent.devResetLink} className="mt-2 block break-all text-primary underline underline-offset-4">
              Reset my password
            </Link>
          </div>
        ) : (
          <p className="text-muted-foreground">Check your inbox. The link is valid for 30 minutes.</p>
        )}
      </div>
    );
  }

  return (
    <form method="post" onSubmit={onSubmit} className="space-y-4" noValidate>
      <Field id="email" label="Email" type="email" autoComplete="email" placeholder="you@example.com" error={error} autoFocus />
      <Submit pending={pending}>Send reset link</Submit>
    </form>
  );
}

export function ResetForm() {
  const router = useRouter();
  const token = useSearchParams().get("token") ?? "";
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);

  async function onSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = Object.fromEntries(new FormData(event.currentTarget)) as Record<string, string>;
    if (data.password !== data.confirm) {
      setError("The passwords do not match.");
      return;
    }
    const parsed = resetSchema.safeParse({ token, password: data.password });
    if (!parsed.success) {
      setError(parsed.error.issues[0].message);
      return;
    }
    setError("");
    setPending(true);
    try {
      await api("/api/auth/reset", { method: "POST", json: parsed.data });
      toast.success("Password updated. Please sign in.");
      router.replace("/login");
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Could not reset the password.");
      setPending(false);
    }
  }

  if (!token) {
    return (
      <p className="text-sm text-muted-foreground">
        This link is missing its token.{" "}
        <Link href="/forgot-password" className="text-primary underline underline-offset-4">
          Request a new one
        </Link>
        .
      </p>
    );
  }

  return (
    <form method="post" onSubmit={onSubmit} className="space-y-4" noValidate>
      <Field id="password" label="New password" type="password" autoComplete="new-password" hint="At least 8 characters, with letters and a number." autoFocus />
      <Field id="confirm" label="Confirm password" type="password" autoComplete="new-password" error={error} />
      <Submit pending={pending}>Update password</Submit>
    </form>
  );
}
