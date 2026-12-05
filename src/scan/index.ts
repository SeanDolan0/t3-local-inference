import path from "node:path";
import type { Document } from "yaml";
import type { T3LocalConfig } from "../config.ts";
import {
  loadConfig,
  parseConfigYaml,
  resolveConfigPath,
} from "../config.ts";
import {
  addProfile,
  buildProfileCandidate,
  buildFreshConfig,
  isProfilePresent,
  readConfigDocument,
  resolveModelsDir,
  writeConfig,
  normalizeConfigPath,
} from "./config.ts";
import { findModels } from "./finder.ts";
import { normalizeModelId } from "./gguf.ts";
import type {
  DiscoveredModel,
  ProfileCandidate,
  ScanOptions,
  ScanResult,
} from "./types.ts";

/**
 * Scans `modelsDir` for local EXL3 and GGUF models and scaffolds missing
 * Launch Profiles into the master YAML config.
 *
 * Existing Launch Profiles are never modified or overwritten: a model is
 * skipped when a profile already matches by ID or by normalized
 * modelPath/modelName. With `--dry-run` nothing is written to disk.
 */
export async function scanModels(options: ScanOptions = {}): Promise<ScanResult> {
  const configPath = options.configPath
    ? path.resolve(options.configPath)
    : resolveConfigPath();

  let existing: T3LocalConfig | undefined;
  let doc: Document | null = null;

  let docResult;
  try {
    docResult = await readConfigDocument(configPath);
  } catch {
    // File exists but isn't valid YAML; ignore its contents.
    docResult = null;
  }
  if (docResult) {
    doc = docResult.doc;
    try {
      existing = parseConfigYaml(docResult.raw);
    } catch {
      // File exists but isn't valid config; ignore its contents.
    }
  } else {
    try {
      existing = await loadConfig(configPath);
    } catch {
      // No usable config yet; we will create one when there are models to add.
    }
  }

  const modelsDir = resolveModelsDir(options.modelsDir, existing);
  const discovered = await findModels(modelsDir, {
    maxDepth: options.maxDepth,
  });

  options.log?.(
    `t3-local scan: discovered ${discovered.length} model(s) in ${modelsDir}`,
  );

  const added: DiscoveredModel[] = [];
  const skipped: ScanResult["skipped"] = [];

  for (const model of discovered) {
    const candidate = buildProfileCandidate(model);

    let present = false;
    if (doc) {
      present = isProfilePresent(doc, candidate);
    } else if (existing) {
      present = isProfilePresentInConfig(existing, candidate);
    }

    if (present) {
      options.log?.(
        `t3-local scan: skipping ${model.id} (launch profile already present)`,
      );
      skipped.push({ model, reason: "launch profile already present" });
      continue;
    }

    options.log?.(`t3-local scan: adding launch profile ${model.id}`);
    added.push(model);
    if (doc && !options.dryRun) {
      addProfile(doc, candidate);
    }
  }

  let wrote = false;
  if (!options.dryRun && added.length > 0) {
    if (doc) {
      await writeConfig(doc, configPath, existing ?? fallbackConfig(modelsDir));
      wrote = true;
    } else {
      const fresh = buildFreshConfig(modelsDir, added);
      await writeConfig(null, configPath, fresh);
      wrote = true;
    }
  }

  return {
    configPath,
    modelsDir,
    discovered,
    added,
    skipped,
    dryRun: !!options.dryRun,
    wrote,
  };
}

/**
 * Presence check against a parsed (non-round-tripped) config object, used
 * when no round-trip document is available.
 */
function isProfilePresentInConfig(
  config: T3LocalConfig,
  candidate: ProfileCandidate,
): boolean {
  const { id, profile } = candidate;
  if (id in config.profiles) return true;
  const targetPath = profile.modelPath
    ? normalizeConfigPath(profile.modelPath)
    : undefined;
  const targetName = normalizeModelId(profile.alias ?? id);
  for (const existing of Object.values(config.profiles)) {
    if (
      (targetPath &&
        existing.modelPath &&
        normalizeConfigPath(existing.modelPath) === targetPath) ||
      (typeof existing.alias === "string" &&
        normalizeModelId(existing.alias) === targetName)
    ) {
      return true;
    }
  }
  return false;
}

function fallbackConfig(modelsDir: string): T3LocalConfig {
  return {
    daemon: {
      host: "127.0.0.1",
      port: 11435,
      startupTimeoutMs: 120_000,
      idleTimeoutMs: 900_000,
      queueTimeoutMs: 30_000,
      stopGraceMs: 5_000,
    },
    servers: {
      llamaServer: { binaryPath: "llama-server", host: "127.0.0.1", port: 11436 },
    },
    profiles: {},
    modelsDir,
  };
}
