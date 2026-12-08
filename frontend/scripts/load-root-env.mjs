import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import "./root-env.mjs";

const scriptsDir = path.dirname(fileURLToPath(import.meta.url));
const nextBin = path.resolve(scriptsDir, "../node_modules/next/dist/bin/next");
const result = spawnSync(process.execPath, [nextBin, ...process.argv.slice(2)], {
  cwd: path.resolve(scriptsDir, ".."),
  env: process.env,
  stdio: "inherit",
});

if (result.error) {
  console.error(`Could not start Next.js: ${result.error.message}`);
  process.exitCode = 1;
} else {
  process.exitCode = result.status ?? 1;
}
