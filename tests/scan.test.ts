import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { runCli } from "../src/cli.ts";
import {
  loadConfig,
  parseConfigYaml,
  type T3LocalConfig,
} from "../src/config.ts";
import { scanModels } from "../src/scan/index.ts";
import { findModels } from "../src/scan/finder.ts";
import {
  GgufValueType,
  readGgufHeader,
  extractGgufModelInfo,
  reasoningHint,
  normalizeModelId,
  ggufProfileId,
} from "../src/scan/gguf.ts";
import { readHfConfig } from "../src/scan/hf.ts";
import type { DiscoveredModel } from "../src/scan/types.ts";

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    const fn = cleanupQueue.pop()!;
    await fn();
  }
});

function tmpDir(prefix = "t3-scan-"): Promise<string> {
  return fs.mkdtemp(path.join(os.tmpdir(), prefix));
}

function track(dir: string): void {
  cleanupQueue.push(() => fs.rm(dir, { recursive: true, force: true }));
}

/* ------------------------------------------------------------------ */
/* Synthetic GGUF binary helpers                                      */
/* ------------------------------------------------------------------ */

function u32le(n: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(n);
  return b;
}

function u64le(n: number): Buffer {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(n));
  return b;
}

function str8(s: string): Buffer {
  return Buffer.concat([u64le(s.length), Buffer.from(s, "utf8")]);
}

function kv(
  key: string,
  type: number,
  value: unknown,
): Buffer {
  const parts: Buffer[] = [str8(key), u32le(type)];
  switch (type) {
    case GgufValueType.STRING:
      parts.push(str8(String(value)));
      break;
    case GgufValueType.UINT64:
      parts.push(u64le(Number(value)));
      break;
    case GgufValueType.UINT32:
      parts.push(u32le(Number(value)));
      break;
    case GgufValueType.INT32: {
      const b = Buffer.alloc(4);
      b.writeInt32LE(Number(value));
      parts.push(b);
      break;
    }
    case GgufValueType.BOOL:
      parts.push(Buffer.from([value ? 1 : 0]));
      break;
    case GgufValueType.ARRAY: {
      const arr = value as { elementType: number; items: unknown[] };
      parts.push(u32le(arr.elementType), u64le(arr.items.length));
      for (const item of arr.items) {
        if (arr.elementType === GgufValueType.STRING) {
          parts.push(str8(String(item)));
        } else if (arr.elementType === GgufValueType.UINT32) {
          parts.push(u32le(Number(item)));
        } else {
          throw new Error(`unsupported test array elementType ${arr.elementType}`);
        }
      }
      break;
    }
    default:
      throw new Error(`unsupported test value type ${type}`);
  }
  return Buffer.concat(parts);
}

/**
 * Builds a synthetic GGUF v2/v3 header buffer with the given key-value
 * metadata pairs.
 */
function buildGguf(
  version: 2 | 3,
  kvs: Array<[string, number, unknown]>,
): Buffer {
  const kvBuffers = kvs.map(([key, type, value]) => kv(key, type, value));
  return Buffer.concat([
    Buffer.from("GGUF"),
    u32le(version),
    u64le(0), // tensor_count
    u64le(kvBuffers.length),
    ...kvBuffers,
  ]);
}

async function writeGgufFile(
  dir: string,
  fileName: string,
  version: 2 | 3,
  kvs: Array<[string, number, unknown]>,
): Promise<string> {
  const filePath = path.join(dir, fileName);
  await fs.writeFile(filePath, buildGguf(version, kvs));
  return filePath;
}

const COMMON_KV: Array<[string, number, unknown]> = [
  ["general.name", GgufValueType.STRING, "Qwen3-8B"],
  ["general.architecture", GgufValueType.STRING, "llama"],
  ["llama.context_length", GgufValueType.UINT32, 131072],
  [
    "tokenizer.chat_template",
    GgufValueType.STRING,
    "{% if messages[0]['role'] == 'system' %}## thinking\n{% endif %}",
  ],
];

/* ------------------------------------------------------------------ */
/* GGUF header reader tests                                           */
/* ------------------------------------------------------------------ */

describe("GGUF header reader", () => {
  test("parses a GGUF v2 header and extracts model metadata", async () => {
    const dir = await tmpDir();
    track(dir);
    const filePath = await writeGgufFile(dir, "qwen3-8b.gguf", 2, COMMON_KV);

    const metadata = await readGgufHeader(filePath);
    expect(metadata.version).toBe(2);
    expect(metadata.metadataKvCount).toBe(4);

    const info = extractGgufModelInfo(metadata);
    expect(info.name).toBe("Qwen3-8B");
    expect(info.architecture).toBe("llama");
    expect(info.contextLength).toBe(131072);
    expect(info.chatTemplate).toContain("## thinking");
    expect(info.reasoning).toBe(true);
  });

  test("parses a GGUF v3 header", async () => {
    const dir = await tmpDir();
    track(dir);
    const filePath = await writeGgufFile(dir, "model.gguf", 3, [
      ["general.name", GgufValueType.STRING, "Llama-3.1-8B"],
      ["general.architecture", GgufValueType.STRING, "llama"],
      ["llama.context_length", GgufValueType.UINT64, 8192],
    ]);

    const metadata = await readGgufHeader(filePath);
    expect(metadata.version).toBe(3);
    const info = extractGgufModelInfo(metadata);
    expect(info.name).toBe("Llama-3.1-8B");
    expect(info.contextLength).toBe(8192);
    expect(info.reasoning).toBe(false);
  });

  test("detects reasoning from chat template hints", () => {
    expect(reasoningHint("## thinking\n{{ prompt }}")).toBe(true);
    expect(reasoningHint("{% if thinking %}/think{% endif %}")).toBe(true);
    expect(reasoningHint("<|reasoning|>{{ answer }}")).toBe(true);
    expect(reasoningHint("{{ prompt }}")).toBe(false);
    expect(reasoningHint(undefined)).toBe(false);
  });

  test("rejects non-GGUF files and unsupported versions", async () => {
    const dir = await tmpDir();
    track(dir);

    const notGguf = path.join(dir, "not.gguf");
    await fs.writeFile(notGguf, Buffer.from("NOPE"));
    await expect(readGgufHeader(notGguf)).rejects.toThrow(/GGUF/);

    const badVersion = path.join(dir, "bad.gguf");
    await fs.writeFile(
      badVersion,
      Buffer.concat([
        Buffer.from("GGUF"),
        u32le(1), // unsupported version
        u64le(0),
        u64le(0),
      ]),
    );
    await expect(readGgufHeader(badVersion)).rejects.toThrow(/version/);
  });

  test("derives profile id from GGUF name and file name", () => {
    expect(ggufProfileId("/models/Qwen3-8B.gguf", "Qwen3-8B")).toBe(
      "qwen3-8b",
    );
    expect(ggufProfileId("/models/My Cool Model.gguf", undefined)).toBe(
      "my-cool-model",
    );
    expect(normalizeModelId("Qwen3-8B")).toBe("qwen3-8b");
    expect(normalizeModelId("A__Weird!!Name")).toBe("a-weird-name");
  });
});

/* ------------------------------------------------------------------ */
/* EXL3 / HuggingFace config.json reader tests                        */
/* ------------------------------------------------------------------ */

describe("EXL3 / HF config reader", () => {
  test("reads EXL3 config.json with quantization_config and safetensors", async () => {
    const dir = await tmpDir();
    track(dir);
    await fs.writeFile(
      path.join(dir, "config.json"),
      JSON.stringify({
        model_type: "llama",
        architectures: ["LlamaForCausalLM"],
        max_position_embeddings: 131072,
        quantization_config: { version: 3, quant_method: "exl3" },
      }),
    );
    await fs.writeFile(path.join(dir, "model-00001-of-00002.safetensors"), "");

    const info = await readHfConfig(dir);
    expect(info.contextLength).toBe(131072);
    expect(info.architecture).toBe("LlamaForCausalLM");
    expect(info.modelType).toBe("llama");
    expect(info.quantization).toBe("exl3");
    expect(info.reasoning).toBe(false);
  });

  test("qualifies via quantization_config without safetensors", async () => {
    const dir = await tmpDir();
    track(dir);
    await fs.writeFile(
      path.join(dir, "config.json"),
      JSON.stringify({
        architectures: ["ExLlamaV3"],
        max_position_embeddings: 4096,
        quantization_config: {},
      }),
    );

    const info = await readHfConfig(dir);
    expect(info.contextLength).toBe(4096);
    expect(info.quantization).toBeUndefined();
  });

  test("returns empty info for missing or malformed config.json", async () => {
    const dir = await tmpDir();
    track(dir);
    const info = await readHfConfig(dir);
    expect(info).toEqual({
      contextLength: undefined,
      maxTokens: undefined,
      architecture: undefined,
      modelType: undefined,
      quantization: undefined,
      reasoning: false,
    });
  });
});

/* ------------------------------------------------------------------ */
/* Finder tests                                                       */
/* ------------------------------------------------------------------ */

describe("finder", () => {
  test("discovers an EXL3 model directory", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    const modelDir = path.join(modelsDir, "Qwen3-8B-EXL3");
    await fs.mkdir(modelDir, { recursive: true });
    await fs.writeFile(
      path.join(modelDir, "config.json"),
      JSON.stringify({
        model_type: "llama",
        architectures: ["LlamaForCausalLM"],
        max_position_embeddings: 131072,
        quantization_config: { quant_method: "exl3" },
      }),
    );
    await fs.writeFile(
      path.join(modelDir, "model-00001-of-00002.safetensors"),
      "",
    );

    const models = await findModels(modelsDir);
    expect(models).toHaveLength(1);
    const model = models[0]!;
    expect(model.kind).toBe("exl3");
    expect(model.path).toBe(modelDir);
    expect(model.contextWindow).toBe(131072);
    expect(model.architecture).toBe("LlamaForCausalLM");
    expect(model.quantization).toBe("exl3");
  });

  test("discovers a standalone GGUF file", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    const filePath = await writeGgufFile(
      modelsDir,
      "qwen3-8b.gguf",
      2,
      COMMON_KV,
    );

    const models = await findModels(modelsDir);
    expect(models).toHaveLength(1);
    expect(models[0]!.kind).toBe("gguf");
    expect(models[0]!.path).toBe(filePath);
    expect(models[0]!.contextWindow).toBe(131072);
    expect(models[0]!.reasoning).toBe(true);
  });

  test("groups multi-part GGUF shards into one entry pointing at shard 1", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    const shard1 = await writeGgufFile(
      modelsDir,
      "model-00001-of-00003.gguf",
      2,
      COMMON_KV,
    );
    await writeGgufFile(modelsDir, "model-00002-of-00003.gguf", 2, COMMON_KV);
    await writeGgufFile(modelsDir, "model-00003-of-00003.gguf", 2, COMMON_KV);
    // Unrelated standalone GGUF.
    await writeGgufFile(modelsDir, "other.gguf", 2, [
      ["general.name", 8, "Other"],
      ["general.architecture", 8, "llama"],
    ]);

    const models = await findModels(modelsDir);
    expect(models).toHaveLength(2);

    const grouped = models.find((m) => m.path === shard1)!;
    expect(grouped.kind).toBe("gguf");
    expect(grouped.id).toBe("qwen3-8b");
    // Shards 2 and 3 must not appear as separate entries.
    expect(
      models.some((m) => m.path.includes("00002-of-00003")),
    ).toBe(false);
    expect(
      models.some((m) => m.path.includes("00003-of-00003")),
    ).toBe(false);
    // Standalone file is its own entry.
    expect(models.some((m) => m.path.endsWith("other.gguf"))).toBe(true);
  });

  test("treats shards without shard 1 as standalone files", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    await writeGgufFile(modelsDir, "model-00002-of-00003.gguf", 2, COMMON_KV);

    const models = await findModels(modelsDir);
    expect(models).toHaveLength(1);
    expect(models[0]!.path).toContain("00002-of-00003");
  });

  test("ignores invalid GGUF files and non-model directories", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    await fs.writeFile(modelsDir + "/broken.gguf", Buffer.from("GGUF\x01\x00\x00\x00"));
    await fs.mkdir(modelsDir + "/not-a-model", { recursive: true });
    await fs.writeFile(modelsDir + "/not-a-model/readme.txt", "hello");

    const models = await findModels(modelsDir);
    expect(models).toHaveLength(0);
  });

  test("bounds walk depth (default 3 levels)", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    // modelsDir(0) -> a(1) -> b(2) -> c(3, model) -> d(4) -> e(5, model)
    const deep = path.join(modelsDir, "a", "b", "c");
    const deeper = path.join(modelsDir, "a", "b", "c", "d", "e");
    await fs.mkdir(deeper, { recursive: true });
    for (const dir of [deep, deeper]) {
      await fs.writeFile(
        path.join(dir, "config.json"),
        JSON.stringify({
          architectures: ["LlamaForCausalLM"],
          max_position_embeddings: 4096,
          quantization_config: {},
        }),
      );
      await fs.writeFile(path.join(dir, "model.safetensors"), "");
    }

    const found = await findModels(modelsDir);
    // c at depth 3 is within the default bound; e at depth 5 is not.
    expect(found.map((m) => m.path)).toContain(deep);
    expect(found.map((m) => m.path)).not.toContain(deeper);
  });

  test("respects a smaller maxDepth", async () => {
    const modelsDir = await tmpDir();
    track(modelsDir);
    // modelsDir(0) -> a(1) -> b(2, model). With maxDepth 1, b is not reached.
    const deep = path.join(modelsDir, "a", "b");
    await fs.mkdir(deep, { recursive: true });
    await fs.writeFile(
      path.join(deep, "config.json"),
      JSON.stringify({ architectures: ["LlamaForCausalLM"], quantization_config: {} }),
    );
    await fs.writeFile(path.join(deep, "model.safetensors"), "");

    const found = await findModels(modelsDir, { maxDepth: 1 });
    expect(found).toHaveLength(0);

    const foundDeep = await findModels(modelsDir, { maxDepth: 2 });
    expect(foundDeep).toHaveLength(1);
  });
});

/* ------------------------------------------------------------------ */
/* scanModels / config merge tests                                    */
/* ------------------------------------------------------------------ */

function makeExistingConfig(dir: string): {
  cfgPath: string;
  content: string;
} {
  const cfgPath = path.join(dir, "config.yaml");
  const content = `
daemon:
  host: 127.0.0.1
  port: 11435
profiles:
  qwen4-gguf:
    server: llama-server
    modelPath: __EXISTING__
    contextWindow: 131072
    gpuLayers: 999
    flashAttn: on
  llama3-8b:
    server: llama-server
    modelPath: __LLAMA3__
    alias: Llama3-8B
`;
  return { cfgPath, content };
}

describe("scanModels config merge", () => {
  test("skips models that already have a launch profile by path or id", async () => {
    const dir = await tmpDir();
    track(dir);
    const existingPath = path.join(dir, "models", "existing.gguf");
    const llama3Path = path.join(dir, "models", "llama3.gguf");
    await fs.mkdir(path.dirname(existingPath), { recursive: true });

    const { cfgPath, content: template } = makeExistingConfig(dir);
    const content = template
      .replace("__EXISTING__", existingPath)
      .replace("__LLAMA3__", llama3Path);
    await fs.writeFile(cfgPath, content);

    // existing.gguf -> matches qwen4-gguf by modelPath -> skipped
    await writeGgufFile(
      path.dirname(existingPath),
      "existing.gguf",
      2,
      [["general.name", 8, "Existing"], ["general.architecture", 8, "llama"]],
    );
    // A differently-named GGUF whose id collides with llama3-8b -> skipped by id.
    await writeGgufFile(
      path.dirname(llama3Path),
      "llama3.gguf",
      2,
      [["general.name", 8, "Llama3-8B"], ["general.architecture", 8, "llama"]],
    );
    // Brand new model -> added.
    await writeGgufFile(
      dir,
      "brand-new.gguf",
      2,
      [["general.name", 8, "Brand New"], ["general.architecture", 8, "llama"]],
    );

    const result = await scanModels({
      configPath: cfgPath,
      modelsDir: dir,
    });

    expect(result.wrote).toBe(true);
    expect(result.dryRun).toBe(false);
    const skippedIds = result.skipped.map((s) => s.model.id);
    expect(skippedIds).toContain("existing");
    expect(skippedIds).toContain("llama3-8b");
    const addedIds = result.added.map((m) => m.id);
    expect(addedIds).toContain("brand-new");

    // Existing profile must be untouched (round-trip preserved).
    const updated = await fs.readFile(cfgPath, "utf8");
    expect(updated).toContain("qwen4-gguf:");
    expect(updated).toContain(`modelPath: ${existingPath}`);
    expect(updated).toContain("gpuLayers: 999");
    expect(updated).toContain("flashAttn: on");
    expect(updated).toContain("llama3-8b:");
    // New profile appended.
    expect(updated).toContain("brand-new:");
    expect(updated).toContain(`modelPath: ${path.join(dir, "brand-new.gguf")}`);

    // Reload and validate the merged config.
    const reloaded = await loadConfig(cfgPath);
    expect(reloaded.profiles["brand-new"]?.modelPath).toBe(
      path.join(dir, "brand-new.gguf"),
    );
    expect(reloaded.profiles["qwen4-gguf"]?.gpuLayers).toBe(999);
  });

  test("does not clobber existing profiles when a model matches by alias", async () => {
    const dir = await tmpDir();
    track(dir);
    const modelPath = path.join(dir, "models", "Llama3-8B.gguf");
    await fs.mkdir(path.dirname(modelPath), { recursive: true });
    await writeGgufFile(
      path.dirname(modelPath),
      path.basename(modelPath),
      2,
      [
        ["general.name", 8, "Llama3-8B"],
        ["general.architecture", 8, "llama"],
      ],
    );

    const cfgPath = path.join(dir, "config.yaml");
    await fs.writeFile(
      cfgPath,
      `
profiles:
  llama3-8b:
    server: llama-server
    modelPath: __PATH__
    alias: Llama3-8B
    contextWindow: 8192
`.replace("__PATH__", modelPath),
    );

    const result = await scanModels({ configPath: cfgPath, modelsDir: dir });
    const skippedIds = result.skipped.map((s) => s.model.id);
    expect(skippedIds).toContain("llama3-8b");
    expect(result.added).toHaveLength(0);
    expect(result.wrote).toBe(false);
  });

  test("dry run does not write anything", async () => {
    const dir = await tmpDir();
    track(dir);
    await writeGgufFile(dir, "new-model.gguf", 2, [
      ["general.name", 8, "New Model"],
      ["general.architecture", 8, "llama"],
    ]);
    const cfgPath = path.join(dir, "config.yaml");
    await fs.writeFile(cfgPath, "profiles:\n  existing:\n    server: llama-server\n    modelPath: /x.gguf\n");

    const before = await fs.readFile(cfgPath, "utf8");
    const result = await scanModels({
      configPath: cfgPath,
      modelsDir: dir,
      dryRun: true,
    });
    const after = await fs.readFile(cfgPath, "utf8");

    expect(result.dryRun).toBe(true);
    expect(result.wrote).toBe(false);
    expect(result.added.map((m) => m.id)).toContain("new-model");
    expect(after).toBe(before);
  });

  test("creates a fresh config when none exists", async () => {
    const dir = await tmpDir();
    track(dir);
    await writeGgufFile(dir, "fresh.gguf", 2, [
      ["general.name", GgufValueType.STRING, "Fresh Model"],
      ["general.architecture", GgufValueType.STRING, "llama"],
      ["llama.context_length", GgufValueType.UINT32, 4096],
    ]);

    const cfgPath = path.join(dir, "config.yaml");
    const result = await scanModels({ configPath: cfgPath, modelsDir: dir });
    expect(result.wrote).toBe(true);
    expect(result.added.map((m) => m.id)).toContain("fresh-model");

    const content = await fs.readFile(cfgPath, "utf8");
    expect(content).toContain("fresh-model:");
    expect(content).toContain(`modelPath: ${path.join(dir, "fresh.gguf")}`);
    expect(content).toContain("modelsDir:");
    const reloaded = await loadConfig(cfgPath);
    expect(reloaded.modelsDir).toBe(dir);
    expect(reloaded.profiles["fresh-model"]?.contextWindow).toBe(4096);
  });

  test("writes nothing when no new models are discovered", async () => {
    const dir = await tmpDir();
    track(dir);
    const cfgPath = path.join(dir, "config.yaml");
    await fs.writeFile(cfgPath, "profiles:\n  existing:\n    server: llama-server\n    modelPath: /x.gguf\n");
    // Empty models dir -> nothing to add.
    const result = await scanModels({ configPath: cfgPath, modelsDir: dir });
    expect(result.wrote).toBe(false);
    expect(result.added).toHaveLength(0);
  });
});

/* ------------------------------------------------------------------ */
/* CLI scan command tests                                             */
/* ------------------------------------------------------------------ */

describe("CLI scan command", () => {
  test("scan discovers models and reports added/skipped", async () => {
    const dir = await tmpDir();
    track(dir);
    await writeGgufFile(dir, "cli-model.gguf", 2, [
      ["general.name", 8, "CLI Model"],
      ["general.architecture", 8, "llama"],
    ]);
    const cfgPath = path.join(dir, "config.yaml");
    await fs.writeFile(
      cfgPath,
      "profiles:\n  cli-model:\n    server: llama-server\n    modelPath: /x.gguf\n",
    );

    const logs: string[] = [];
    const code = await runCli(
      ["scan", "--config", cfgPath, "--models-dir", dir],
      {
        stdout: (line) => logs.push(line),
        stderr: (line) => logs.push(line),
      },
    );

    expect(code).toBe(0);
    const output = logs.join("\n");
    expect(output).toContain("discovered 1 model(s)");
    expect(output).toContain("skipped 1");
    expect(output).toContain("cli-model [gguf]");
  });

  test("scan --dry-run does not write config", async () => {
    const dir = await tmpDir();
    track(dir);
    await writeGgufFile(dir, "dry.gguf", 2, [
      ["general.name", 8, "Dry"],
      ["general.architecture", 8, "llama"],
    ]);
    const cfgPath = path.join(dir, "config.yaml");
    await fs.writeFile(cfgPath, "profiles: {}\n");

    const logs: string[] = [];
    await runCli(
      ["scan", "--config", cfgPath, "--models-dir", dir, "--dry-run"],
      {
        stdout: (line) => logs.push(line),
        stderr: (line) => logs.push(line),
      },
    );

    const content = await fs.readFile(cfgPath, "utf8");
    expect(content).toBe("profiles: {}\n");
    expect(logs.join("\n")).toContain("dryRun=true");
  });

  test("scan writes a new profile without dry-run", async () => {
    const dir = await tmpDir();
    track(dir);
    await writeGgufFile(dir, "write-me.gguf", 2, [
      ["general.name", 8, "Write Me"],
      ["general.architecture", 8, "llama"],
    ]);
    const cfgPath = path.join(dir, "config.yaml");
    await fs.writeFile(cfgPath, "profiles:\n  seed:\n    server: llama-server\n    modelPath: /seed.gguf\n");

    const logs: string[] = [];
    const code = await runCli(["scan", "--config", cfgPath, "--models-dir", dir], {
      stdout: (line) => logs.push(line),
      stderr: (line) => logs.push(line),
    });

    expect(code).toBe(0);
    const content = await fs.readFile(cfgPath, "utf8");
    expect(content).toContain("write-me:");
    expect(logs.join("\n")).toContain("wrote=true");
  });

  test("streams past >1 MiB tokenizer arrays in GGUF v3 to read chat_template", async () => {
    const dir = await tmpDir();
    track(dir);
    const bigTokens = Array.from({ length: 40_000 }, (_, i) => `token_${i.toString().padStart(6, "0")}_padding_bytes`);
    const filePath = await writeGgufFile(dir, "large-vocab.gguf", 3, [
      ["general.architecture", GgufValueType.STRING, "qwen4exp"],
      ["general.name", GgufValueType.STRING, "Qwen4-Large-Vocab"],
      ["qwen4exp.context_length", GgufValueType.UINT32, 262144],
      [
        "tokenizer.ggml.tokens",
        GgufValueType.ARRAY,
        { elementType: GgufValueType.STRING, items: bigTokens },
      ],
      [
        "tokenizer.chat_template",
        GgufValueType.STRING,
        "{% if enable_thinking %}<think>{% endif %}",
      ],
    ]);

    const stat = await fs.stat(filePath);
    expect(stat.size).toBeGreaterThan(1_048_576);

    const metadata = await readGgufHeader(filePath);
    const info = extractGgufModelInfo(metadata);
    expect(info.name).toBe("Qwen4-Large-Vocab");
    expect(info.architecture).toBe("qwen4exp");
    expect(info.contextLength).toBe(262144);
    expect(info.reasoning).toBe(true);
  });

  test("extracts EXL3 text_config context, tokenizer_config reasoning, maxTokens, and skips existing modelName profiles", async () => {
    const dir = await tmpDir();
    track(dir);
    const exl3Dir = path.join(dir, "Qwen4-35B-exl3");
    await fs.mkdir(exl3Dir, { recursive: true });
    await fs.writeFile(
      path.join(exl3Dir, "config.json"),
      JSON.stringify({
        architectures: ["Qwen4MoeForConditionalGeneration"],
        model_type: "qwen4_moe",
        text_config: { max_position_embeddings: 262144 },
        quantization_config: { quant_method: "exl3" },
      }),
    );
    await fs.writeFile(
      path.join(exl3Dir, "tokenizer_config.json"),
      JSON.stringify({ chat_template: "{% if enable_thinking %}<think>{% endif %}" }),
    );
    await fs.writeFile(path.join(exl3Dir, "model.safetensors"), "");

    const cfgPath = path.join(dir, "config.yaml");
    const first = await scanModels({ configPath: cfgPath, modelsDir: dir });
    expect(first.added).toHaveLength(1);
    const loaded = await loadConfig(cfgPath);
    const profile = loaded.profiles["qwen4-35b-exl3"]!;
    expect(profile.server).toBe("tabby-api");
    expect(profile.contextWindow).toBe(262144);
    expect(profile.maxTokens).toBe(32768);
    expect(profile.reasoning).toBe(true);

    // An existing profile matched only by modelName (without modelPath) must not duplicate.
    await fs.writeFile(
      cfgPath,
      `
profiles:
  custom-qwen4:
    server: tabby-api
    modelName: Qwen4-35B-exl3
    maxSeqLen: 131072
`,
    );
    const rescan = await scanModels({ configPath: cfgPath, modelsDir: dir });
    expect(rescan.added).toHaveLength(0);
    expect(rescan.skipped).toHaveLength(1);
  });
});
