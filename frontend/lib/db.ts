import { PrismaClient } from "@prisma/client";
import { PrismaTiDBCloud } from "@tidbcloud/prisma-adapter";

// Queries go through the TiDB Cloud serverless driver, which talks to TiDB
// over HTTPS. Serverless hosts such as Vercel cannot reliably hold the raw
// MySQL TCP + TLS connection that Prisma's native engine opens, and HTTPS
// needs no CA file. Prisma CLI commands (migrate, generate) still use
// DATABASE_URL directly.
function createClient() {
  const url = process.env.DATABASE_URL;
  if (!url) throw new Error("DATABASE_URL is not set");
  return new PrismaClient({
    adapter: new PrismaTiDBCloud({ url }),
    log: process.env.NODE_ENV === "development" ? ["error", "warn"] : ["error"],
  });
}

// One client per server process (Next.js hot reload would otherwise open a new
// client on every edit in development).
const globalForPrisma = globalThis as unknown as { prisma?: PrismaClient };

export const db = globalForPrisma.prisma ?? createClient();

if (process.env.NODE_ENV !== "production") globalForPrisma.prisma = db;
