import type { LaunchProfile } from "../config.ts";

export type ModelKind = "exl3" | "gguf";

/**
 * A model discovered on disk by `t3-local scan`.
 */
export interface DiscoveredModel {
  id: string;
  name: string;
  path: string;
  kind: ModelKind;
  contextWindow?: number;
  maxTokens?: number;
  architecture?: string;
  quantization?: string;
  reasoning?: boolean;
}

/**
 * Options for {@link scanModels}.
 */
export interface ScanOptions {
  configPath?: string;
  modelsDir?: string;
  dryRun?: boolean;
  maxDepth?: number;
  log?(message: string): void;
}

/**
 * Result of running {@link scanModels}.
 */
export interface ScanResult {
  configPath: string;
  modelsDir: string;
  discovered: DiscoveredModel[];
  added: DiscoveredModel[];
  skipped: Array<{ model: DiscoveredModel; reason: string }>;
  dryRun: boolean;
  wrote: boolean;
}

/**
 * A Launch Profile candidate built from a discovered model, ready to be
 * merged into the master YAML config.
 */
export interface ProfileCandidate {
  id: string;
  profile: LaunchProfile;
}
