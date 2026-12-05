import { existsSync } from "node:fs";
import path from "node:path";
import { loadConfig, resolveConfigPath, type T3LocalConfig } from "./config.ts";
import { resolveEffortMap } from "./thinking.ts";

export interface ValidationResult {
  valid: boolean;
  configPath: string;
  profileCount: number;
  profiles: string[];
  errors: string[];
  warnings: string[];
}

/**
 * Validates `config.yaml` syntax, schema constraints, and non-fatal runtime
 * warnings (such as missing model files or unmapped default thinking levels).
 */
export async function validateConfigFile(
  configPath?: string,
): Promise<ValidationResult> {
  const targetPath = configPath ? path.resolve(configPath) : resolveConfigPath();
  let config: T3LocalConfig;
  try {
    config = await loadConfig(targetPath);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return {
      valid: false,
      configPath: targetPath,
      profileCount: 0,
      profiles: [],
      errors: [message],
      warnings: [],
    };
  }

  const warnings: string[] = [];
  for (const profile of Object.values(config.profiles)) {
    if (profile.modelPath && !existsSync(profile.modelPath)) {
      warnings.push(
        `profiles.${profile.id}.modelPath does not exist on disk: ${profile.modelPath}`,
      );
    }

    const efforts = profile.thinking?.efforts;
    const defaultLevel = profile.thinking?.defaultLevel;
    if (efforts && defaultLevel !== undefined) {
      const effortMap = resolveEffortMap(profile);
      const isSupported =
        efforts.includes(defaultLevel) ||
        (effortMap !== undefined && effortMap[defaultLevel] !== undefined);
      if (!isSupported) {
        warnings.push(
          `profiles.${profile.id}.thinking.defaultLevel "${defaultLevel}" is not in thinking.efforts [${efforts.join(", ")}]`,
        );
      }
    }
  }

  const profileIds = Object.keys(config.profiles);
  return {
    valid: true,
    configPath: targetPath,
    profileCount: profileIds.length,
    profiles: profileIds,
    errors: [],
    warnings,
  };
}

/**
 * JSON Schema describing the `t3-local` master `config.yaml` format.
 */
export const CONFIG_JSON_SCHEMA = {
  $schema: "https://json-schema.org/draft/2020-12/schema",
  title: "T3 Local Master Configuration",
  type: "object",
  required: ["profiles"],
  additionalProperties: false,
  properties: {
    modelsDir: {
      type: "string",
      description: "Directory scanned by `t3-local scan` and `t3-local probe` (default: ~/.local/share/models).",
    },
    daemon: {
      type: "object",
      additionalProperties: false,
      properties: {
        host: { type: "string", default: "127.0.0.1" },
        port: { type: "integer", minimum: 0, maximum: 65535, default: 11435 },
        startupTimeoutMs: { type: "number", exclusiveMinimum: 0, default: 120000 },
        idleTimeoutMs: { type: "number", minimum: 0, default: 900000 },
        queueTimeoutMs: { type: "number", exclusiveMinimum: 0, default: 30000 },
        stopGraceMs: { type: "number", minimum: 0, default: 5000 },
        preloadModel: { type: "string", description: "Launch Profile ID to start immediately when daemon boots." },
      },
    },
    servers: {
      type: "object",
      additionalProperties: false,
      properties: {
        llamaServer: {
          type: "object",
          additionalProperties: false,
          properties: {
            binaryPath: { type: "string", default: "llama-server" },
            host: { type: "string", default: "127.0.0.1" },
            port: { type: "integer", minimum: 0, maximum: 65535, default: 11436 },
          },
        },
        tabbyApi: {
          type: "object",
          additionalProperties: false,
          properties: {
            pythonPath: { type: "string" },
            entryScript: { type: "string", default: "main.py" },
            workingDir: { type: "string" },
            host: { type: "string", default: "127.0.0.1" },
            port: { type: "integer", minimum: 0, maximum: 65535, default: 11437 },
            modelDir: { type: "string" },
          },
        },
      },
    },
    profiles: {
      type: "object",
      minProperties: 1,
      additionalProperties: {
        type: "object",
        required: ["server"],
        additionalProperties: false,
        properties: {
          server: { type: "string", enum: ["llama-server", "tabby-api"] },
          modelPath: { type: "string" },
          modelName: { type: "string" },
          modelDir: { type: "string" },
          alias: { type: "string" },
          name: { type: "string" },
          pin: { type: "boolean" },
          reasoning: { type: "boolean" },
          toolCall: { type: "boolean" },
          input: { type: "array", items: { type: "string", enum: ["text", "image"] } },
          api: { type: "string", enum: ["openai-completions", "openai-responses"] },
          contextWindow: { type: "number" },
          maxTokens: { type: "number" },
          thinking: {
            type: "object",
            additionalProperties: false,
            properties: {
              mode: { type: "string" },
              efforts: { type: "array", items: { type: "string" } },
              defaultLevel: { type: "string" },
              effortMap: { type: "object", additionalProperties: { type: "string" } },
              offMode: {
                type: "string",
                enum: ["reasoning_effort", "enable_thinking", "chat_template_kwargs"],
              },
            },
          },
          compat: {
            type: "object",
            additionalProperties: false,
            properties: {
              supportsDeveloperRole: { type: "boolean" },
              supportsUsageInStreaming: { type: "boolean" },
              supportsReasoningEffort: { type: "boolean" },
              reasoningEffortMap: { type: "object", additionalProperties: { type: "string" } },
              reasoningContentField: { type: "string" },
            },
          },
          gpuLayers: { type: "number" },
          flashAttn: { type: "string", enum: ["on", "off", "auto"] },
          parallel: { type: "number" },
          threads: { type: "number" },
          cpuMoe: { type: "boolean" },
          moeCacheMib: { type: "number" },
          moeCacheCpuShare: { type: "number" },
          loadMode: { type: "string" },
          lazyMode: { type: "string" },
          overrideTensors: { type: "array", items: { type: "string" } },
          cacheRam: { type: "number" },
          jinja: { type: "boolean" },
          reasoningFormat: { type: "string" },
          reasoningMode: { type: "string", enum: ["on", "off", "auto"] },
          reasoningBudget: { type: "integer", minimum: -1 },
          temperature: { type: "number" },
          topP: { type: "number" },
          topK: { type: "number" },
          minP: { type: "number" },
          extraArgs: { type: "array", items: { type: "string" } },
          backend: { type: "string" },
          maxSeqLen: { type: "number" },
          cacheSize: { type: "number" },
          cacheMode: { type: "string" },
          maxBatchSize: { type: "number" },
          gpuSplitAuto: { type: "boolean" },
          autosplitReserve: { type: "array", items: { type: "number" } },
          cpuMoeSplitExperts: { type: "number" },
          cpuMoeThreads: { type: "number" },
          cpuMoePinnedArena: { type: "boolean" },
          ngramRam: { type: "boolean" },
          chunkSize: { type: "number" },
          outputChunking: { type: "boolean" },
          warmup: { type: "boolean" },
          toolFormat: { type: "string" },
          disableAuth: { type: "boolean" },
        },
      },
    },
  },
} as const;
