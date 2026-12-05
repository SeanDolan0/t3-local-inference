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

function deriveDefaultMaxTokens(
  contextWindow: number | undefined,
  explicitMaxTokens: number | undefined,
): number {
  if (explicitMaxTokens !== undefined) return explicitMaxTokens;
  if (contextWindow === undefined) return 8192;
  if (contextWindow >= 131072) return 32768;
  if (contextWindow >= 16384) return Math.min(16384, Math.floor(contextWindow / 4));
  return Math.min(4096, contextWindow);
}

/**
 * Reads an existing config YAML file as a round-trip capable document so new
 * profiles can be added without touching or reformatting existing ones.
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
 * Builds a Launch Profile candidate from a discovered model with pre-populated
 * context window, output limit, and reasoning defaults.
 */
export function buildProfileCandidate(
  model: DiscoveredModel,
): ProfileCandidate {
  const isExl3 = model.kind === "exl3";
  const maxTokens = deriveDefaultMaxTokens(model.contextWindow, model.maxTokens);
  const profile: LaunchProfile = isExl3
    ? {
        id: model.id,
        server: "tabby-api",
        modelName: path.basename(model.path),
        modelDir: path.dirname(model.path),
        modelPath: model.path,
        name: model.name,
        maxTokens,
      }
    : {
        id: model.id,
        server: "llama-server",
        modelPath: model.path,
        alias: model.name,
        name: model.name,
        maxTokens,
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
 * Normalizes a filesystem path for comparison.
 */
export function normalizeConfigPath(modelPath: string): string {
  return path.resolve(modelPath).replace(/\/+$/, "");
}

/**
 * Returns true when a Launch Profile already exists in the config document
 * for the given candidate, matching by profile ID, modelPath, modelName, or alias.
 */
export function isProfilePresent(
  doc: Document,
  candidate: ProfileCandidate,
): boolean {
  const profiles = doc.get("profiles");
  if (!(profiles instanceof YAMLMap)) return false;

  const { id, profile } = candidate;
  if (profiles.has(id)) return true;

  const targetPath = profile.modelPath
    ? normalizeConfigPath(profile.modelPath)
    : undefined;
  const candidateNames = new Set(
    [id, profile.alias, profile.modelName]
      .filter((value): value is string => typeof value === "string" && value.trim() !== "")
      .map(normalizeModelId),
  );

  for (const item of profiles.items) {
    const map = item.value as YAMLMap | undefined;
    if (!(map instanceof YAMLMap)) continue;

    const existingPath = map.get("modelPath");
    if (targetPath && typeof existingPath === "string") {
      if (normalizeConfigPath(existingPath) === targetPath) return true;
    }

    for (const key of ["alias", "modelName"] as const) {
      const existingVal = map.get(key);
      if (
        typeof existingVal === "string" &&
        candidateNames.has(normalizeModelId(existingVal))
      ) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Adds a new profile to the config document's profiles map, creating the map
 * when missing without touching existing profiles.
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
 * Writes a config file, preserving formatting when round-tripped from an
 * existing document or emitting clean YAML for a fresh file.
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
 * Resolves the effective models directory from explicit option, existing config,
 * or default `~/.local/share/models`.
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
 * Builds a minimal valid config object for a fresh config file.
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
