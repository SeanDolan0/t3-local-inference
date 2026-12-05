import fs from "node:fs/promises";
import path from "node:path";
import { reasoningHint } from "./gguf.ts";

export interface HfModelInfo {
  contextLength: number | undefined;
  architecture: string | undefined;
  modelType: string | undefined;
  quantization: string | undefined;
  reasoning: boolean;
}

const EMPTY: HfModelInfo = {
  contextLength: undefined,
  architecture: undefined,
  modelType: undefined,
  quantization: undefined,
  reasoning: false,
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return (
    typeof value === "object" && value !== null && !Array.isArray(value)
  );
}

function toFiniteNumber(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  return undefined;
}

/**
 * Reads an EXL3 / HuggingFace `config.json` from a model directory and
 * extracts the metadata used for launch-profile scaffolding.
 *
 * EXL3 (ExLlamaV3) model directories are identified by a `config.json`
 * alongside `.safetensors` weight shards, typically with an EXL3
 * `quantization_config`.
 */
export async function readHfConfig(
  modelDir: string,
): Promise<HfModelInfo> {
  const configPath = path.join(modelDir, "config.json");
  let raw: string;
  try {
    raw = await fs.readFile(configPath, "utf8");
  } catch {
    return { ...EMPTY };
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    return { ...EMPTY };
  }
  if (!isRecord(parsed)) return { ...EMPTY };

  const contextLength = toFiniteNumber(parsed.max_position_embeddings);
  const architectures = parsed.architectures;
  const architecture =
    Array.isArray(architectures) && typeof architectures[0] === "string"
      ? architectures[0]!
      : undefined;
  const modelType =
    typeof parsed.model_type === "string" ? parsed.model_type : undefined;

  const quantizationConfig = parsed.quantization_config;
  let quantization: string | undefined;
  if (isRecord(quantizationConfig)) {
    quantization =
      typeof quantizationConfig.quant_method === "string"
        ? (quantizationConfig.quant_method as string)
        : typeof quantizationConfig.version === "string"
          ? String(quantizationConfig.version)
          : undefined;
  }

  const chatTemplate =
    typeof parsed.chat_template === "string" ? parsed.chat_template : undefined;

  return {
    contextLength,
    architecture,
    modelType,
    quantization,
    reasoning: reasoningHint(chatTemplate),
  };
}
