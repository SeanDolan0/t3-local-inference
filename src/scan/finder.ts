import fs from "node:fs/promises";
import path from "node:path";
import type { DiscoveredModel } from "./types.ts";
import {
  readGgufHeader,
  extractGgufModelInfo,
  ggufProfileId,
  normalizeModelId,
} from "./gguf.ts";
import { readHfConfig } from "./hf.ts";

const GGUF_EXT = ".gguf";
const SAFETENSORS_EXT = ".safetensors";
const DEFAULT_MAX_DEPTH = 3;

/**
 * Matches GGUF multi-part shard file names like `model-00001-of-00003.gguf`.
 * Group 1 is the file prefix, group 2 is the 1-based shard index, group 3 is
 * the total shard count.
 */
const SHARD_REGEX = /^(.+)-0000(\d+)-of-0000(\d+)\.gguf$/;

interface FindOptions {
  maxDepth?: number;
}

/**
 * Walks `rootDir` recursively (bounded by `maxDepth`, default 3 levels) and
 * discovers local models:
 *
 * - EXL3 / HuggingFace model directories: folders containing `config.json`
 *   and either `.safetensors` files or a `quantization_config` in
 *   `config.json`.
 * - GGUF files: `.gguf` files. Multi-part shards matching
 *   `*-00001-of-0000N.gguf` are grouped into a single model entry pointing
 *   at shard 1 (`-00001-of-...`).
 *
 * Model weight directories are treated as leaves and not descended into.
 */
export async function findModels(
  rootDir: string,
  options: FindOptions = {},
): Promise<DiscoveredModel[]> {
  const maxDepth = options.maxDepth ?? DEFAULT_MAX_DEPTH;
  const discovered: DiscoveredModel[] = [];
  const ggufFiles: string[] = [];
  const seen = new Set<string>();
  await walk(rootDir, rootDir, 0, maxDepth, discovered, ggufFiles, seen);
  discovered.push(...(await groupGgufShards(ggufFiles)));
  return dedupeIds(discovered);
}

async function walk(
  rootDir: string,
  dir: string,
  depth: number,
  maxDepth: number,
  out: DiscoveredModel[],
  ggufFiles: string[],
  seen: Set<string>,
): Promise<void> {
  let entries;
  try {
    entries = await fs.readdir(dir, { withFileTypes: true });
  } catch {
    return; // skip unreadable directories
  }

  const subdirs: string[] = [];

  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      subdirs.push(full);
    } else if (entry.isFile() && entry.name.endsWith(GGUF_EXT)) {
      if (seen.has(full)) continue;
      seen.add(full);
      ggufFiles.push(full);
    }
  }

  // A directory that looks like a model is a leaf: record it and stop
  // descending so we don't re-scan weight shards as separate models.
  const hfInfo = await isModelDirectory(dir);
  if (hfInfo) {
    if (seen.has(dir)) return;
    seen.add(dir);
    const model = await discoverHf(dir, hfInfo.info);
    if (model) out.push(model);
    return;
  }

  if (depth >= maxDepth) return;

  for (const subdir of subdirs) {
    await walk(rootDir, subdir, depth + 1, maxDepth, out, ggufFiles, seen);
  }
}

/**
 * Groups GGUF multi-part shards into single model entries pointing at shard 1,
 * and returns one entry per shard group plus one entry per non-shard GGUF file.
 */
async function groupGgufShards(ggufFiles: string[]): Promise<DiscoveredModel[]> {
  const processed = new Set<string>();
  const models: DiscoveredModel[] = [];

  // Group shard files by (directory, prefix, total).
  const groups = new Map<
    string,
    { shard1: string | null; members: string[] }
  >();
  for (const file of ggufFiles) {
    const match = file.match(SHARD_REGEX);
    if (!match) continue;
    const [, prefix, shardIndex, total] = match;
    const key = `${path.dirname(file)}\0${prefix}\0${total}`;
    let group = groups.get(key);
    if (!group) {
      group = { shard1: null, members: [] };
      groups.set(key, group);
    }
    group.members.push(file);
    if (shardIndex === "1") group.shard1 = file;
  }

  // Shard sets that have a shard 1 are represented by shard 1 alone.
  const grouped = new Set<string>();
  for (const group of groups.values()) {
    const lead = group.shard1;
    if (!lead) continue;
    for (const member of group.members) grouped.add(member);
    processed.add(lead);
    const model = await discoverGgufSilent(lead);
    if (model) models.push(model);
  }

  // Non-shard files and shards without a shard-1 representative are standalone.
  for (const file of ggufFiles) {
    if (processed.has(file) || grouped.has(file)) continue;
    processed.add(file);
    const model = await discoverGgufSilent(file);
    if (model) models.push(model);
  }

  return models;
}

async function discoverGgufSilent(
  filePath: string,
): Promise<DiscoveredModel | null> {
  let metadata;
  try {
    metadata = await readGgufHeader(filePath);
  } catch {
    // Not a valid GGUF v2/v3 header; skip silently.
    return null;
  }

  const info = extractGgufModelInfo(metadata);
  return {
    id: ggufProfileId(filePath, info.name),
    name: info.name ?? path.basename(filePath, ".gguf"),
    path: filePath,
    kind: "gguf",
    contextWindow: info.contextLength,
    architecture: info.architecture,
    quantization: "gguf",
    reasoning: info.reasoning,
  };
}

/**
 * Returns the HF/EXL3 metadata for `dir` when it qualifies as a model
 * directory, otherwise false.
 *
 * Qualification: contains `config.json` and either `.safetensors` files or a
 * `quantization_config` entry in `config.json`.
 */
async function isModelDirectory(
  dir: string,
): Promise<{ info: Awaited<ReturnType<typeof readHfConfig>> } | false> {
  let entries;
  try {
    entries = await fs.readdir(dir, { withFileTypes: true });
  } catch {
    return false;
  }

  const hasConfig = entries.some(
    (entry) => entry.isFile() && entry.name === "config.json",
  );
  if (!hasConfig) return false;

  const hasSafetensors = entries.some(
    (entry) => entry.isFile() && entry.name.endsWith(SAFETENSORS_EXT),
  );

  let configHasQuantization = false;
  if (!hasSafetensors) {
    try {
      const raw = await fs.readFile(path.join(dir, "config.json"), "utf8");
      const parsed = JSON.parse(raw);
      configHasQuantization =
        typeof parsed === "object" &&
        parsed !== null &&
        !Array.isArray(parsed) &&
        typeof (parsed as Record<string, unknown>).quantization_config !==
          "undefined";
    } catch {
      configHasQuantization = false;
    }
  }

  if (!hasSafetensors && !configHasQuantization) return false;

  const info = await readHfConfig(dir);
  return { info };
}

async function discoverHf(
  modelDir: string,
  info: Awaited<ReturnType<typeof readHfConfig>>,
): Promise<DiscoveredModel | null> {
  const name = path.basename(modelDir);
  return {
    id: normalizeModelId(name),
    name,
    path: modelDir,
    kind: "exl3",
    contextWindow: info.contextLength,
    maxTokens: info.maxTokens,
    architecture: info.architecture,
    quantization: info.quantization,
    reasoning: info.reasoning,
  };
}

/**
 * Ensures discovered model ids are unique by appending `-2`, `-3`, ... to
 * collisions while leaving the first occurrence untouched.
 */
function dedupeIds(models: DiscoveredModel[]): DiscoveredModel[] {
  const counts = new Map<string, number>();
  return models.map((model) => {
    const n = counts.get(model.id) ?? 0;
    counts.set(model.id, n + 1);
    if (n === 0) return model;
    return { ...model, id: `${model.id}-${n + 1}` };
  });
}
