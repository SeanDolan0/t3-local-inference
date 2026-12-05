import type {
  LaunchProfile,
  LaunchProfileCompat,
  T3LocalConfig,
} from "../config.ts";
import { SyncError } from "./types.ts";

export const MANAGED_PROVIDER_ID = "t3-local";
export const MANAGED_API_KEY = "t3-local";

export function buildDaemonBaseUrl(config: T3LocalConfig): string {
  return `http://${config.daemon.host}:${config.daemon.port}/v1`;
}

export function profileDisplayName(profile: LaunchProfile): string {
  return profile.name ?? profile.alias ?? profile.id;
}

export function profileApi(profile: LaunchProfile) {
  return profile.api ?? "openai-completions";
}

export function providerApi(config: T3LocalConfig) {
  const apis = new Set(Object.values(config.profiles).map(profileApi));
  return apis.size === 1 ? [...apis][0]! : "openai-completions";
}

export function profileInput(profile: LaunchProfile): Array<"text" | "image"> {
  return profile.input ?? ["text"];
}

export function profileCost() {
  return { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
}

export function definedCompat(
  compat: LaunchProfileCompat | undefined,
  options: { includeReasoningEffortMap?: boolean } = {},
): LaunchProfileCompat | undefined {
  if (!compat) return undefined;
  const includeReasoningEffortMap = options.includeReasoningEffortMap ?? true;
  const result: LaunchProfileCompat = {};
  if (compat.supportsDeveloperRole !== undefined) {
    result.supportsDeveloperRole = compat.supportsDeveloperRole;
  }
  if (compat.supportsUsageInStreaming !== undefined) {
    result.supportsUsageInStreaming = compat.supportsUsageInStreaming;
  }
  if (compat.supportsReasoningEffort !== undefined) {
    result.supportsReasoningEffort = compat.supportsReasoningEffort;
  }
  if (includeReasoningEffortMap && compat.reasoningEffortMap !== undefined) {
    result.reasoningEffortMap = { ...compat.reasoningEffortMap };
  }
  if (compat.reasoningContentField !== undefined) {
    result.reasoningContentField = compat.reasoningContentField;
  }
  return Object.keys(result).length > 0 ? result : undefined;
}

export function parseJsonObject(
  existingContent: string | null,
  targetPath: string,
): Record<string, unknown> {
  if (existingContent === null || existingContent.trim() === "") return {};

  let parsed: unknown;
  try {
    parsed = JSON.parse(existingContent);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new SyncError(`Failed to parse ${targetPath}: ${message}`);
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new SyncError(`${targetPath} must contain a JSON object`);
  }
  return parsed as Record<string, unknown>;
}

export function readObjectProperty(
  root: Record<string, unknown>,
  key: string,
  targetPath: string,
): Record<string, unknown> {
  const value = root[key];
  if (value === undefined) return {};
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new SyncError(`${targetPath} property '${key}' must be an object`);
  }
  return value as Record<string, unknown>;
}

export function stringifyJson(value: unknown): string {
  return `${JSON.stringify(value, null, 2)}\n`;
}

/**
 * Shared model and provider builder for Pi and Oh My Pi (`models.json` / `models.yml`).
 */
export function buildOpenAiCompatModel(
  profile: LaunchProfile,
  providerLevelApi: string,
  extraFields: Record<string, unknown> = {},
  options: { includeReasoningEffortMap?: boolean } = {},
): Record<string, unknown> {
  const model: Record<string, unknown> = {
    id: profile.id,
    name: profileDisplayName(profile),
    reasoning: profile.reasoning ?? false,
    ...extraFields,
    input: profileInput(profile),
  };

  if (profile.api !== undefined && profile.api !== providerLevelApi) {
    model.api = profile.api;
  }
  if (profile.contextWindow !== undefined) {
    model.contextWindow = profile.contextWindow;
  }
  if (profile.maxTokens !== undefined) {
    model.maxTokens = profile.maxTokens;
  }

  const compat = definedCompat(profile.compat, options);
  if (compat) model.compat = compat;

  model.cost = profileCost();
  return model;
}

export function buildOpenAiCompatProvider(
  config: T3LocalConfig,
  baseUrl: string,
  buildModel: (
    profile: LaunchProfile,
    providerLevelApi: string,
  ) => Record<string, unknown>,
) {
  const api = providerApi(config);
  return {
    baseUrl,
    api,
    apiKey: MANAGED_API_KEY,
    models: Object.values(config.profiles).map((profile) =>
      buildModel(profile, api),
    ),
  };
}
