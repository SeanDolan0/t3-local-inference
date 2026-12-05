import path from "node:path";
import fs from "node:fs/promises";

/**
 * Maximum number of bytes read from the front of a GGUF file to parse its
 * metadata key-value section. The header + KV section is small in practice
 * (a few hundred KB at most), so this bounds memory usage for huge model files.
 */
const MAX_HEADER_READ = 1_048_576; // 1 MiB

/** GGUF magic number: "GGUF". */
const MAGIC = new Uint8Array([0x47, 0x47, 0x55, 0x46]); // "GGUF"

/** Supported GGUF header versions. */
type GgufVersion = 2 | 3;

/** GGUF value type codes (GGML quantized tensor metadata). */
enum GgufValueType {
  UINT8 = 0,
  INT8 = 1,
  INT16 = 2,
  INT32 = 3,
  INT64 = 4,
  UINT64 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
}

const TYPE_SIZE: Record<number, number> = {
  [GgufValueType.UINT8]: 1,
  [GgufValueType.INT8]: 1,
  [GgufValueType.INT16]: 2,
  [GgufValueType.INT32]: 4,
  [GgufValueType.INT64]: 8,
  [GgufValueType.UINT64]: 8,
  [GgufValueType.FLOAT32]: 4,
  [GgufValueType.BOOL]: 1,
};

export interface GgufMetadata {
  version: number;
  tensorCount: number;
  metadataKvCount: number;
  values: Map<string, unknown>;
}

export interface GgufModelInfo {
  name: string | undefined;
  architecture: string | undefined;
  contextLength: number | undefined;
  chatTemplate: string | undefined;
  reasoning: boolean;
}

/**
 * Bounds-checked little-endian reader over a Uint8Array.
 */
class GgufReader {
  readonly data: Uint8Array;
  offset = 0;

  constructor(data: Uint8Array) {
    this.data = data;
  }

  require(bytes: number): void {
    if (this.offset + bytes > this.data.length) {
      throw new Error(`Unexpected end of GGUF header (needed ${bytes} bytes)`);
    }
  }

  readUInt8(): number {
    this.require(1);
    return this.data[this.offset++]!;
  }

  readInt8(): number {
    this.require(1);
    const value = this.data[this.offset]!;
    this.offset += 1;
    return value < 128 ? value : value - 256;
  }
  readUInt16LE(): number {
    this.require(2);
    const value =
      this.data[this.offset]! |
      (this.data[this.offset + 1]! << 8);
    this.offset += 2;
    return value;
  }

  readInt16LE(): number {
    this.require(2);
    let value =
      this.data[this.offset]! |
      (this.data[this.offset + 1]! << 8);
    this.offset += 2;
    if (value >= 0x8000) value -= 0x10000;
    return value;
  }

  readUInt32LE(): number {
    this.require(4);
    const value =
      this.data[this.offset]! |
      (this.data[this.offset + 1]! << 8) |
      (this.data[this.offset + 2]! << 16) |
      (this.data[this.offset + 3]! << 24);
    this.offset += 4;
    return value >>> 0;
  }

  readInt32LE(): number {
    this.require(4);
    let value =
      this.data[this.offset]! |
      (this.data[this.offset + 1]! << 8) |
      (this.data[this.offset + 2]! << 16) |
      (this.data[this.offset + 3]! << 24);
    this.offset += 4;
    return value | 0;
  }

  /**
   * Reads a 64-bit little-endian integer as a number. Safe for values that fit
   * in a double (tensor counts, context lengths, etc.).
   */
  readUInt64LE(): number {
    this.require(8);
    const low = this.readUInt32LE();
    const high = this.readUInt32LE();
    return high * 0x100000000 + low;
  }

  readInt64LE(): number {
    this.require(8);
    const low = this.readUInt32LE();
    const high = this.readUInt32LE();
    let value = high * 0x100000000 + low;
    if (value >= 0x8000000000000000) {
      value -= 0x10000000000000000;
    }
    return value;
  }

  readFloat32LE(): number {
    this.require(4);
    const view = new DataView(
      this.data.buffer,
      this.data.byteOffset + this.offset,
      4,
    );
    const value = view.getFloat32(0, true);
    this.offset += 4;
    return value;
  }

  readString(): string {
    const length = this.readUInt64LE();
    this.require(length);
    const bytes = this.data.slice(this.offset, this.offset + length);
    this.offset += length;
    return new TextDecoder().decode(bytes);
  }

  skipValue(type: number): void {
    const size = TYPE_SIZE[type];
    if (size !== undefined) {
      this.offset += size;
      return;
    }
    switch (type) {
      case GgufValueType.STRING: {
        const length = this.readUInt64LE();
        this.offset += length;
        return;
      }
      case GgufValueType.ARRAY: {
        const elementType = this.readUInt8();
        const count = this.readUInt64LE();
        const elementSize = TYPE_SIZE[elementType];
        if (elementSize !== undefined) {
          this.offset += count * elementSize;
        } else {
          // Variable-length elements (strings): read each one.
          for (let i = 0; i < count; i += 1) {
            const len = this.readUInt64LE();
            this.offset += len;
          }
        }
        return;
      }
      default:
        throw new Error(`Unsupported GGUF value type ${type}`);
    }
  }

  readValue(type: number): unknown {
    switch (type) {
      case GgufValueType.UINT8:
        return this.readUInt8();
      case GgufValueType.INT8:
        return this.readInt8();
      case GgufValueType.INT16:
        return this.readInt16LE();
      case GgufValueType.INT32:
        return this.readInt32LE();
      case GgufValueType.INT64:
        return this.readInt64LE();
      case GgufValueType.UINT64:
        return this.readUInt64LE();
      case GgufValueType.FLOAT32:
        return this.readFloat32LE();
      case GgufValueType.BOOL:
        return this.readUInt8() !== 0;
      case GgufValueType.STRING:
        return this.readString();
      case GgufValueType.ARRAY: {
        const elementType = this.readUInt8();
        const count = this.readUInt64LE();
        const items: unknown[] = [];
        for (let i = 0; i < count; i += 1) {
          items.push(this.readValue(elementType));
        }
        return items;
      }
      default:
        throw new Error(`Unsupported GGUF value type ${type}`);
    }
  }
}

/**
 * Reads and parses the GGUF v2/v3 header from the front of a file without
 * native addons. Only the first ~1 MiB is read into memory.
 */
export async function readGgufHeader(filePath: string): Promise<GgufMetadata> {
  const handle = await fs.open(filePath, "r");
  try {
    const { size } = await handle.stat();
    const length = Math.min(Number(size), MAX_HEADER_READ);
    const buffer = Buffer.alloc(length);
    const { bytesRead } = await handle.read(buffer, 0, length, 0);
    // Copy the read bytes into a fresh buffer so the view starts at offset 0
    // regardless of any internal Buffer pooling in `Buffer.alloc`.
    const data = new Uint8Array(Buffer.from(buffer.subarray(0, bytesRead)));
    return parseGgufHeader(data);
  } finally {
    await handle.close();
  }
}

/**
 * Parses a GGUF v2/v3 header from a byte buffer (at least the header + KV
 * section). Throws on truncated or unrecognizable headers.
 */
export function parseGgufHeader(data: Uint8Array): GgufMetadata {
  const reader = new GgufReader(data);

  const magic = data.slice(0, 4);
  if (magic.length !== 4 || !magic.every((b, i) => b === MAGIC[i]!)) {
    throw new Error("Not a GGUF file: missing 'GGUF' magic");
  }
  reader.offset = 4;

  const rawVersion = reader.readUInt32LE();
  let version: GgufVersion;
  if (rawVersion === 2 || rawVersion === 3) {
    version = rawVersion;
  } else {
    throw new Error(`Unsupported GGUF version ${rawVersion}; expected 2 or 3`);
  }

  const tensorCount = reader.readUInt64LE();
  const metadataKvCount = reader.readUInt64LE();

  const values = new Map<string, unknown>();
  for (let i = 0; i < metadataKvCount; i += 1) {
    const key = reader.readString();
    const type = reader.readUInt8();
    const value = reader.readValue(type);
    values.set(key, value);
  }

  return {
    version,
    tensorCount,
    metadataKvCount,
    values,
  };
}

/**
 * Extracts the model metadata fields used for launch-profile scaffolding from
 * a parsed GGUF header.
 */
export function extractGgufModelInfo(
  metadata: GgufMetadata,
): GgufModelInfo {
  const { values } = metadata;
  const name = values.get("general.name");
  const architecture = values.get("general.architecture");

  let contextLength: number | undefined;
  if (typeof architecture === "string") {
    const archKey = `${architecture}.context_length`;
    const archValue = values.get(archKey);
    contextLength = toFiniteNumber(archValue);
  }
  // Fall back to the generic key used by some writers.
  if (contextLength === undefined) {
    contextLength = toFiniteNumber(values.get("general.context_length"));
  }

  const chatTemplate =
    typeof values.get("tokenizer.chat_template") === "string"
      ? (values.get("tokenizer.chat_template") as string)
      : undefined;

  const reasoning = reasoningHint(chatTemplate);

  return {
    name: typeof name === "string" ? name : undefined,
    architecture: typeof architecture === "string" ? architecture : undefined,
    contextLength,
    chatTemplate,
    reasoning,
  };
}

function toFiniteNumber(value: unknown): number | undefined {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "bigint") {
    const n = Number(value);
    return Number.isFinite(n) ? n : undefined;
  }
  return undefined;
}

/**
 * Heuristic: a model is a reasoning model when its chat template contains
 * thinking/reasoning delimiters such as `## thinking`, `/think`, or `<|reasoning|>`.
 */
export function reasoningHint(chatTemplate: string | undefined): boolean {
  if (!chatTemplate) return false;
  const lower = chatTemplate.toLowerCase();
  return (
    lower.includes("think") ||
    lower.includes("reasoning") ||
    lower.includes("## thinking") ||
    lower.includes("/think") ||
    lower.includes("<|reasoning|>") ||
    lower.includes(" reasoning ")
  );
}

/**
 * Derives a filesystem-safe model id from a model name.
 */
export function normalizeModelId(name: string): string {
  return name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 80) || "model";
}

/**
 * Suggests a profile id for a GGUF model based on its file name, falling back
 * to the GGUF `general.name` when available.
 */
export function ggufProfileId(filePath: string, name: string | undefined): string {
  const base = path.basename(filePath, ".gguf");
  const fromName = name ? normalizeModelId(name) : "";
  const fromFile = normalizeModelId(base);
  return fromName || fromFile || "model";
}
