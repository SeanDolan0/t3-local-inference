import fs from "node:fs/promises";
import type { T3LocalConfig } from "../config.ts";
import { writeFileAtomic } from "./atomic.ts";
import { ompWriter } from "./omp.ts";
import { openCodeWriter } from "./opencode.ts";
import { piWriter } from "./pi.ts";
import { resolveSyncPaths } from "./paths.ts";
import { buildDaemonBaseUrl } from "./shared.ts";
import {
  DEFAULT_SYNC_TARGETS,
  HARNESS_TARGETS,
  type HarnessTarget,
  type HarnessWriter,
  type SyncOptions,
  type SyncPaths,
  type SyncResult,
} from "./types.ts";

export * from "./types.ts";
export { resolveSyncPaths } from "./paths.ts";

export const HARNESS_WRITERS: Record<HarnessTarget, HarnessWriter> = {
  pi: piWriter,
  opencode: openCodeWriter,
  omp: ompWriter,
};

async function readOptionalFile(targetPath: string): Promise<string | null> {
  try {
    return await fs.readFile(targetPath, "utf8");
  } catch (error) {
    if (
      typeof error === "object" &&
      error !== null &&
      "code" in error &&
      error.code === "ENOENT"
    ) {
      return null;
    }
    throw error;
  }
}

async function fileExists(targetPath: string): Promise<boolean> {
  try {
    await fs.access(targetPath);
    return true;
  } catch {
    return false;
  }
}

function dedupeTargets(targets: readonly HarnessTarget[]): HarnessTarget[] {
  return [...new Set(targets)];
}

/**
 * Chooses sync targets. An explicit `only` list always wins. When
 * `isHarnessInstalled` is provided, only harnesses that are installed or
 * already have a config file on disk are synced. Otherwise defaults to Pi and
 * OpenCode plus Oh My Pi when its config already exists.
 */
export async function resolveSyncTargets(options: {
  only?: readonly HarnessTarget[];
  paths: SyncPaths;
  isHarnessInstalled?: (target: HarnessTarget) => boolean;
}): Promise<HarnessTarget[]> {
  if (options.only !== undefined) {
    return dedupeTargets(options.only);
  }

  if (options.isHarnessInstalled) {
    const targets: HarnessTarget[] = [];
    for (const target of HARNESS_TARGETS) {
      const configPath = HARNESS_WRITERS[target].path(options.paths);
      if (options.isHarnessInstalled(target) || (await fileExists(configPath))) {
        targets.push(target);
      }
    }
    return targets;
  }

  const targets = [...DEFAULT_SYNC_TARGETS];
  if (await fileExists(options.paths.omp)) {
    targets.push("omp");
  }
  return targets;
}

/**
 * Non-destructively merges the managed `t3-local` provider block into each
 * selected Agent Harness config, preserving unrelated providers and settings.
 */
export async function syncHarnesses(
  options: SyncOptions,
): Promise<SyncResult[]> {
  const paths: SyncPaths = {
    ...resolveSyncPaths(),
    ...options.paths,
  };
  const targets = await resolveSyncTargets({
    only: options.only,
    paths,
    isHarnessInstalled: options.isHarnessInstalled,
  });
  const baseUrl = options.baseUrl ?? buildDaemonBaseUrl(options.config);
  const dryRun = options.dryRun ?? false;
  const results: SyncResult[] = [];

  for (const target of targets) {
    const writer = HARNESS_WRITERS[target];
    const targetPath = writer.path(paths);
    const existingContent = await readOptionalFile(targetPath);

    const content = await writer.render(existingContent, {
      config: options.config,
      baseUrl,
      targetPath,
    });
    const changed = existingContent !== content;

    if (changed && !dryRun) {
      await writeFileAtomic(targetPath, content);
    }

    results.push({
      target,
      path: targetPath,
      changed,
      dryRun,
      content,
    });
  }

  return results;
}
