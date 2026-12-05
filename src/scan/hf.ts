import fs from "node:fs/promises";
import path from "node:path";
import { reasoningHint } from "./gguf.ts";

export interface HfModelInfo {
  contextLength: number | undefined;
  maxTokens: number | undefined;
  architecture: string | undefined;
  modelType: string | undefined;
  quantization: string | undefined;
  reasoning: boolean;
  chatTemplate?: string;
  layerCount?: number;
  expertCount?: number;
  activeExpertCount?: number;
  bitsPerWeight?: number;
}

const EMPTY: HfModelInfo = {
  contextLength: undefined,
  maxTokens: undefined,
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

async function readJsonRecord(
  filePath: string,
): Promise<Record<string, unknown> | null> {
  let raw: string;
  try {
    raw = await fs.readFile(filePath, "utf8");
  } catch {
    return null;
  }

  try {
    const parsed: unknown = JSON.parse(raw);
    return isRecord(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/**
 * Reads an EXL3 / HuggingFace `config.json` (plus optional `tokenizer_config.json`)
 * from a model directory and extracts metadata for Launch Profile scaffolding.
 */
export async function readHfConfig(modelDir: string): Promise<HfModelInfo> {
  const parsed = await readJsonRecord(path.join(modelDir, "config.json"));
  if (!parsed) return { ...EMPTY };

  const textConfig = isRecord(parsed.text_config) ? parsed.text_config : null;
  const contextLength =
    toFiniteNumber(parsed.max_position_embeddings) ??
    (textConfig ? toFiniteNumber(textConfig.max_position_embeddings) : undefined);

  const maxTokens =
    toFiniteNumber(parsed.max_output_tokens) ??
    toFiniteNumber(parsed.max_new_tokens) ??
    (textConfig
      ? (toFiniteNumber(textConfig.max_output_tokens) ??
          toFiniteNumber(textConfig.max_new_tokens))
      : undefined);

  const architectures = parsed.architectures;
  const architecture =
    Array.isArray(architectures) && typeof architectures[0] === "string"
      ? architectures[0]!
      : undefined;
  const modelType =
    typeof parsed.model_type === "string" ? parsed.model_type : undefined;

  const quantizationConfig = parsed.quantization_config;
  let quantization: string | undefined;
  let bitsPerWeight: number | undefined;
  if (isRecord(quantizationConfig)) {
    quantization =
      typeof quantizationConfig.quant_method === "string"
        ? quantizationConfig.quant_method
        : typeof quantizationConfig.version === "string"
          ? String(quantizationConfig.version)
          : undefined;
    bitsPerWeight =
      toFiniteNumber(quantizationConfig.bits) ??
      toFiniteNumber(quantizationConfig.bpw);
  }

  const layerCount =
    toFiniteNumber(parsed.num_hidden_layers) ??
    (textConfig ? toFiniteNumber(textConfig.num_hidden_layers) : undefined);
  const expertCount =
    toFiniteNumber(parsed.num_experts) ??
    toFiniteNumber(parsed.num_local_experts) ??
    (textConfig
      ? (toFiniteNumber(textConfig.num_experts) ??
          toFiniteNumber(textConfig.num_local_experts))
      : undefined);
  const activeExpertCount =
    toFiniteNumber(parsed.num_experts_per_tok) ??
    (textConfig ? toFiniteNumber(textConfig.num_experts_per_tok) : undefined);

  let chatTemplate =
    typeof parsed.chat_template === "string" ? parsed.chat_template : undefined;
  if (!chatTemplate) {
    const tokenizerCfg = await readJsonRecord(
      path.join(modelDir, "tokenizer_config.json"),
    );
    if (tokenizerCfg && typeof tokenizerCfg.chat_template === "string") {
      chatTemplate = tokenizerCfg.chat_template;
    }
  }
  if (!chatTemplate) {
    try {
      const rawJinja = await fs.readFile(
        path.join(modelDir, "chat_template.jinja"),
        "utf8",
      );
      if (rawJinja.trim() !== "") {
        chatTemplate = rawJinja;
      }
    } catch {
      // Optional file
    }
  }

  return {
    contextLength,
    maxTokens,
    architecture,
    modelType,
    quantization,
    reasoning: reasoningHint(chatTemplate),
    ...(chatTemplate !== undefined ? { chatTemplate } : {}),
    ...(layerCount !== undefined ? { layerCount } : {}),
    ...(expertCount !== undefined ? { expertCount } : {}),
    ...(activeExpertCount !== undefined ? { activeExpertCount } : {}),
    ...(bitsPerWeight !== undefined ? { bitsPerWeight } : {}),
  };
}
