import type { T3LocalConfig } from "../config.ts";

/** Agent Harness configuration formats supported by `t3-local sync`. */
export type HarnessTarget = "pi" | "opencode" | "omp";

export const HARNESS_TARGETS: readonly HarnessTarget[] = [
  "pi",
  "opencode",
  "omp",
];

/** Harnesses synced when `--only` is not supplied. */
export const DEFAULT_SYNC_TARGETS: readonly HarnessTarget[] = [
  "pi",
  "opencode",
];

/** Injectable paths for every managed Agent Harness config file. */
export interface SyncPaths {
  pi: string;
  opencode: string;
  omp: string;
}

export interface SyncWriterContext {
  config: T3LocalConfig;
  baseUrl: string;
  targetPath: string;
}

/**
 * Extensible contract for translating Launch Profiles into one Agent Harness
 * config format. `existingContent` is the raw file text, or null when absent.
 */
export interface HarnessWriter {
  readonly target: HarnessTarget;
  path(paths: SyncPaths): string;
  render(
    existingContent: string | null,
    context: SyncWriterContext,
  ): string | Promise<string>;
}

export interface SyncOptions {
  config: T3LocalConfig;
  /** Overrides for any subset of the default harness paths. */
  paths?: Partial<SyncPaths>;
  /** When supplied, syncs exactly these targets instead of the defaults. */
  only?: readonly HarnessTarget[];
  /** Optional detector for installed harness binaries when `only` is omitted. */
  isHarnessInstalled?: (target: HarnessTarget) => boolean;
  dryRun?: boolean;
  /** Overrides the Proxy Daemon URL derived from `config.daemon`. */
  baseUrl?: string;
}

export interface SyncResult {
  target: HarnessTarget;
  path: string;
  changed: boolean;
  dryRun: boolean;
  /** Serialized content that was written, or would be written on a dry run. */
  content: string;
}

/** Raised when a harness config file cannot be merged safely. */
export class SyncError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SyncError";
  }
}
