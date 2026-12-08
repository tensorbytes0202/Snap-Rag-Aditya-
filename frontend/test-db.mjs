import "./scripts/root-env.mjs";

import { PrismaClient } from "@prisma/client";

const prisma = new PrismaClient();

async function main() {
    await prisma.$connect();

    console.log("Prisma connected to TiDB successfully!");

    const result = await prisma.$queryRaw`SELECT VERSION()`;

    console.log("Database version:", result);
}

main()
    .catch((error) => {
        const code = error && typeof error === "object" && "code" in error
            ? String(error.code)
            : "unknown";
        console.error(`Prisma connection failed (error code: ${code}). Check DATABASE_URL and TLS configuration.`);
        process.exitCode = 1;
    })
    .finally(async () => {
        await prisma.$disconnect();
    });