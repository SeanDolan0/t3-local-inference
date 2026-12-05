import os from "node:os";
import path from "node:path";
import fs from "node:fs/promises";
import {
  parseDocument,
  stringify,
  YAMLMap,
  type Document,
} from "yaml";
import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import type { DiscoveredModel, ProfileCandidate } from "./types.ts";
import { normalizeModelId } from "./gguf.ts";

const DEFAULT_MODELS_DIR = path.join(os.homedir(), ".local/share/models");

/**
 * Reads an existing config YAML file as a round-trip capable document so new
 * profiles can be added without touching or reformatting existing ones.
 * Returns null when the config file does not exist yet.
 */
export async function readConfigDocument(
  configPath: string,
): Promise<{ doc: Document; raw: string } | null> {
  let raw: string;
  try {
    raw = await fs.readFile(configPath, "utf8");
  } catch {
    return null;
  }
  const doc = parseDocument(raw);
  return { doc, raw };
}

/**
 * Builds a Launch Profile candidate from a discovered model. The profile is
 * intentionally minimal: server, model path, alias, and context window. The
 * operator can refine hardware flags later.
 */
export function buildProfileCandidate(
  model: DiscoveredModel,
): ProfileCandidate {
  const isExl3 = model.kind === "exl3";
  const profile: LaunchProfile = isExl3
    ? {
        id: model.id,
        server: "tabby-api",
        modelName: path.basename(model.path),
        modelDir: path.dirname(model.path),
        modelPath: model.path,
        name: model.name,
      }
    : {
        id: model.id,
        server: "llama-server",
        modelPath: model.path,
        alias: model.name,
        name: model.name,
      };
  if (model.contextWindow !== undefined) {
    profile.contextWindow = model.contextWindow;
  }
  if (model.reasoning) {
    profile.reasoning = true;
  }
  return { id: model.id, profile };
}

/**
 * Normalizes a filesystem path for comparison (resolved, trailing separators
 * removed).
 */
export function normalizeConfigPath(modelPath: string): string {
  return path.resolve(modelPath).replace(/\/+$/, "");
}

/**
 * Returns true when a launch profile already exists in the config document
 * for the given candidate, matching by profile ID or by normalized
 * modelPath/modelName. Existing profiles are never considered for overwrite.
 */
export function isProfilePresent(
  doc: Document,
  candidate: ProfileCandidate,
): boolean {
  const profiles = doc.get("profiles");
  if (!(profiles instanceof YAMLMap)) return false;

  const { id, profile } = candidate;

  // Match by profile id.
  if (profiles.has(id)) return true;

  const targetPath = profile.modelPath
    ? normalizeConfigPath(profile.modelPath)
    : undefined;
  const targetName = normalizeModelId(profile.alias ?? id);

  for (const item of profiles.items) {
    const map = item.value as YAMLMap | undefined;
    if (!(map instanceof YAMLMap)) continue;

    const modelPath = map.get("modelPath");
    if (targetPath && typeof modelPath === "string") {
      if (normalizeConfigPath(modelPath) === targetPath) return true;
    }

    const alias = map.get("alias");
    if (typeof alias === "string" && normalizeModelId(alias) === targetName) {
      return true;
    }
  }

  return false;
}

/**
 * Adds a new profile to the config document's profiles map, creating the map
 * when missing. Does not touch any existing profile.
 */
export function addProfile(doc: Document, candidate: ProfileCandidate): void {
  const existing = doc.get("profiles");
  const profiles =
    existing instanceof YAMLMap ? existing : new YAMLMap();
  if (!(existing instanceof YAMLMap)) {
    doc.set("profiles", profiles);
  }
  profiles.set(candidate.id, candidate.profile);
}

/**
 * Writes a (possibly new) config file. When the document was round-tripped
 * from an existing file this preserves all existing profiles and formatting;
 * when creating a fresh config it emits a minimal valid YAML document.
 */
export async function writeConfig(
  doc: Document | null,
  configPath: string,
  fallback: T3LocalConfig,
): Promise<void> {
  await fs.mkdir(path.dirname(configPath), { recursive: true });
  const text = doc ? doc.toString() : stringify(fallback);
  await fs.writeFile(configPath, text, "utf8");
}

/**
 * Resolves the effective models directory: explicit option > existing config
 * value > default `~/.local/share/models`.
 */
export function resolveModelsDir(
  option: string | undefined,
  existing: T3LocalConfig | undefined,
): string {
  if (option) return option;
  if (existing?.modelsDir) return existing.modelsDir;
  return DEFAULT_MODELS_DIR;
}

/**
 * Builds a minimal valid config object for a fresh config file containing
 * only the discovered models as profiles.
 */
export function buildFreshConfig(
  modelsDir: string,
  models: DiscoveredModel[],
): T3LocalConfig {
  const profiles: Record<string, LaunchProfile> = {};
  for (const model of models) {
    const { id, profile } = buildProfileCandidate(model);
    profiles[id] = profile;
  }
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
    profiles,
    modelsDir,
  };
}

/**
 * Serializes a config object to YAML for a fresh config file.
 */
export function serializeConfig(config: T3LocalConfig): string {
  return stringify(config);
}
