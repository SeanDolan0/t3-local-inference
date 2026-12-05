import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import {
  definedCompat,
  MANAGED_API_KEY,
  MANAGED_PROVIDER_ID,
  parseJsonObject,
  profileCost,
  profileDisplayName,
  profileInput,
  providerApi,
  readObjectProperty,
  stringifyJson,
} from "./shared.ts";
import type {
  HarnessWriter,
  SyncPaths,
  SyncWriterContext,
} from "./types.ts";

/** Pi model entries carry static metadata so `--no-extensions` tasks work. */
function buildPiModel(
  profile: LaunchProfile,
  providerLevelApi: string,
): Record<string, unknown> {
  const model: Record<string, unknown> = {
    id: profile.id,
    name: profileDisplayName(profile),
    reasoning: profile.reasoning ?? false,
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

  const compat = definedCompat(profile.compat);
  if (compat) model.compat = compat;

  model.cost = profileCost();
  return model;
}

export function buildPiProvider(config: T3LocalConfig, baseUrl: string) {
  const api = providerApi(config);
  return {
    baseUrl,
    api,
    apiKey: MANAGED_API_KEY,
    models: Object.values(config.profiles).map((profile) =>
      buildPiModel(profile, api),
    ),
  };
}

export const piWriter: HarnessWriter = {
  target: "pi",
  displayName: "Pi",
  path(paths: SyncPaths) {
    return paths.pi;
  },
  render(existingContent, context: SyncWriterContext) {
    const root = parseJsonObject(existingContent, context.targetPath);
    const providers = readObjectProperty(root, "providers", context.targetPath);

    return stringifyJson({
      ...root,
      providers: {
        ...providers,
        [MANAGED_PROVIDER_ID]: buildPiProvider(context.config, context.baseUrl),
      },
    });
  },
};
