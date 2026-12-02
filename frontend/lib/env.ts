import "server-only";

// Server-side configuration. Everything secret stays here: none of these
// values is ever sent to the browser (no NEXT_PUBLIC_ prefix).

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`Missing required environment variable ${name}`);
  return value;
}

export const env = {
  get sessionSecret() {
    const secret = required("SESSION_SECRET");
    if (secret.length < 32) throw new Error("SESSION_SECRET must be at least 32 characters");
    return new TextEncoder().encode(secret);
  },
  /** Shared with the RAG service, which verifies the access tokens we mint. */
  get jwtSecret() {
    return new TextEncoder().encode(required("JWT_SECRET_KEY"));
  },
  get jwtAlgorithm() {
    return process.env.JWT_ALGORITHM || "HS256";
  },
  get ragServiceUrl() {
    return (process.env.RAG_SERVICE_URL || "http://localhost:8001").replace(/\/+$/, "");
  },
  /** Public base URL of this app (e.g. https://snaprag.example.com), used in emailed links. */
  get appUrl(): string | null {
    return process.env.APP_URL ? process.env.APP_URL.replace(/\/+$/, "") : null;
  },
  get isProduction() {
    return process.env.NODE_ENV === "production";
  },
};
