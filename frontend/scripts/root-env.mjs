import path from "node:path";
import { fileURLToPath } from "node:url";
import nextEnv from "@next/env";

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
const { loadEnvConfig } = nextEnv;
loadEnvConfig(path.resolve(scriptsDir, "../.."));
