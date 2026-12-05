import os from "node:os";
import path from "node:path";
import type { SyncPaths } from "./types.ts";

/** Resolves default Agent Harness config paths from HOME and XDG overrides. */
export function resolveSyncPaths(
  env: Record<string, string | undefined> = process.env,
): SyncPaths {
  const home = env.HOME?.trim() || os.homedir();
  const xdgConfig = env.XDG_CONFIG_HOME?.trim();
  const configHome = xdgConfig ? path.resolve(xdgConfig) : path.join(home, ".config");

  return {
    pi: path.join(home, ".pi", "agent", "models.json"),
    opencode: path.join(configHome, "opencode", "opencode.json"),
    omp: path.join(home, ".omp", "agent", "models.yml"),
  };
}
