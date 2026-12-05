import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import {
  buildOpenAiCompatModel,
  buildOpenAiCompatProvider,
  MANAGED_PROVIDER_ID,
} from "./shared.ts";
import {
  SyncError,
  type HarnessWriter,
  type SyncPaths,
  type SyncWriterContext,
} from "./types.ts";

function parseYamlObject(
  existingContent: string | null,
  targetPath: string,
): Record<string, unknown> {
  if (existingContent === null || existingContent.trim() === "") return {};

  let parsed: unknown;
  try {
    parsed = Bun.YAML.parse(existingContent);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new SyncError(`Failed to parse ${targetPath}: ${message}`);
  }

  if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
    throw new SyncError(`${targetPath} must contain a YAML mapping`);
  }
  return parsed as Record<string, unknown>;
}

function readProviders(
  root: Record<string, unknown>,
  targetPath: string,
): Record<string, unknown> {
  const value = root.providers;
  if (value === undefined) return {};
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new SyncError(`${targetPath} property 'providers' must be a mapping`);
  }
  return value as Record<string, unknown>;
}

function buildOmpModel(
  profile: LaunchProfile,
  providerLevelApi: string,
): Record<string, unknown> {
  const extra: Record<string, unknown> = {};
  if (profile.thinking) {
    extra.thinking = {
      ...(profile.thinking.mode !== undefined
        ? { mode: profile.thinking.mode }
        : {}),
      ...(profile.thinking.efforts !== undefined
        ? { efforts: [...profile.thinking.efforts] }
        : {}),
      ...(profile.thinking.defaultLevel !== undefined
        ? { defaultLevel: profile.thinking.defaultLevel }
        : {}),
      ...(profile.thinking.effortMap !== undefined
        ? { effortMap: { ...profile.thinking.effortMap } }
        : {}),
    };
  }
  extra.supportsTools = profile.toolCall ?? true;

  return buildOpenAiCompatModel(profile, providerLevelApi, extra);
}

export function buildOmpProvider(config: T3LocalConfig, baseUrl: string) {
  return buildOpenAiCompatProvider(config, baseUrl, buildOmpModel);
}

export const ompWriter: HarnessWriter = {
  target: "omp",
  path(paths: SyncPaths) {
    return paths.omp;
  },
  render(existingContent, context: SyncWriterContext) {
    const root = parseYamlObject(existingContent, context.targetPath);
    const providers = readProviders(root, context.targetPath);

    const next = {
      ...root,
      providers: {
        ...providers,
        [MANAGED_PROVIDER_ID]: buildOmpProvider(
          context.config,
          context.baseUrl,
        ),
      },
    };

    const text = Bun.YAML.stringify(next, null, 2);
    return text.endsWith("\n") ? text : `${text}\n`;
  },
};
