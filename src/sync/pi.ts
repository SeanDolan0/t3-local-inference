import type { T3LocalConfig } from "../config.ts";
import { buildPiThinkingLevelMap } from "../thinking.ts";
import {
  buildOpenAiCompatModel,
  buildOpenAiCompatProvider,
  MANAGED_PROVIDER_ID,
  parseJsonObject,
  readObjectProperty,
  stringifyJson,
} from "./shared.ts";
import type {
  HarnessWriter,
  SyncPaths,
  SyncWriterContext,
} from "./types.ts";

export function buildPiProvider(config: T3LocalConfig, baseUrl: string) {
  return buildOpenAiCompatProvider(config, baseUrl, (profile, api) => {
    const thinkingLevelMap = buildPiThinkingLevelMap(profile);
    return buildOpenAiCompatModel(
      profile,
      api,
      thinkingLevelMap ? { thinkingLevelMap } : {},
      { includeReasoningEffortMap: false },
    );
  });
}

export const piWriter: HarnessWriter = {
  target: "pi",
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
