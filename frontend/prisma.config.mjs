import path from "node:path";
import { fileURLToPath } from "node:url";
import nextEnv from "@next/env";

const configDir = path.dirname(fileURLToPath(import.meta.url));
const { loadEnvConfig } = nextEnv;
loadEnvConfig(path.resolve(configDir, ".."));

const config = {
  schema: "prisma/schema.prisma",
};

export default config;
