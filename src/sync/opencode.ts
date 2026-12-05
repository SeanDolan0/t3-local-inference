import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import { buildOpenCodeVariants } from "../thinking.ts";
import {
  MANAGED_API_KEY,
  MANAGED_PROVIDER_ID,
  parseJsonObject,
  profileDisplayName,
  readObjectProperty,
  stringifyJson,
} from "./shared.ts";
import type {
  HarnessWriter,
  SyncPaths,
  SyncWriterContext,
} from "./types.ts";

const OPENCODE_SCHEMA = "https://opencode.ai/config.json";

function buildOpenCodeModel(profile: LaunchProfile): Record<string, unknown> {
  const model: Record<string, unknown> = {
    name: profileDisplayName(profile),
  };

  if (profile.contextWindow !== undefined || profile.maxTokens !== undefined) {
    const limit: Record<string, number> = {};
    if (profile.contextWindow !== undefined) limit.context = profile.contextWindow;
    if (profile.maxTokens !== undefined) limit.output = profile.maxTokens;
    model.limit = limit;
  }

  model.reasoning = profile.reasoning ?? false;
  model.tool_call = profile.toolCall ?? true;
  const variants = buildOpenCodeVariants(profile);
  if (variants) {
    model.variants = variants;
  }
  return model;
}

export function buildOpenCodeProvider(config: T3LocalConfig, baseUrl: string) {
  const models: Record<string, unknown> = {};
  for (const profile of Object.values(config.profiles)) {
    models[profile.id] = buildOpenCodeModel(profile);
  }

  return {
    npm: "@ai-sdk/openai-compatible",
    name: "T3 Local",
    options: {
      baseURL: baseUrl,
      apiKey: MANAGED_API_KEY,
    },
    models,
  };
}

export const openCodeWriter: HarnessWriter = {
  target: "opencode",
  path(paths: SyncPaths) {
    return paths.opencode;
  },
  render(existingContent, context: SyncWriterContext) {
    const root = parseJsonObject(existingContent, context.targetPath);
    const providers = readObjectProperty(root, "provider", context.targetPath);

    return stringifyJson({
      ...(root.$schema === undefined ? { $schema: OPENCODE_SCHEMA } : {}),
      ...root,
      provider: {
        ...providers,
        [MANAGED_PROVIDER_ID]: buildOpenCodeProvider(
          context.config,
          context.baseUrl,
        ),
      },
    });
  },
};
