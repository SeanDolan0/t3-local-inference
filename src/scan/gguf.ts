import path from "node:path";
import fs from "node:fs/promises";

/** Read chunk size for streaming GGUF metadata headers from disk. */
const FILE_BUFFER_SIZE = 65_536;

/** GGUF magic number: "GGUF". */
const MAGIC = new Uint8Array([0x47, 0x47, 0x55, 0x46]);

/** Supported GGUF header versions. */
type GgufVersion = 2 | 3;

/** Official GGUF value type codes (uint32_t little-endian). */
export enum GgufValueType {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12,
}

const FIXED_TYPE_SIZE: Record<number, number> = {
  [GgufValueType.UINT8]: 1,
  [GgufValueType.INT8]: 1,
  [GgufValueType.UINT16]: 2,
  [GgufValueType.INT16]: 2,
  [GgufValueType.UINT32]: 4,
  [GgufValueType.INT32]: 4,
  [GgufValueType.FLOAT32]: 4,
  [GgufValueType.BOOL]: 1,
  [GgufValueType.UINT64]: 8,
  [GgufValueType.INT64]: 8,
  [GgufValueType.FLOAT64]: 8,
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
  layerCount?: number;
  expertCount?: number;
  activeExpertCount?: number;
}

interface ByteSource {
  readExact(bytes: number): Promise<Uint8Array>;
  skip(bytes: number): Promise<void>;
}

class MemoryByteSource implements ByteSource {
  private offset = 0;

  constructor(private readonly data: Uint8Array) {}

  async readExact(bytes: number): Promise<Uint8Array> {
    if (bytes < 0 || this.offset + bytes > this.data.length) {
      throw new Error(`Unexpected end of GGUF header (needed ${bytes} bytes)`);
    }
    const slice = this.data.subarray(this.offset, this.offset + bytes);
    this.offset += bytes;
    return slice;
  }

  async skip(bytes: number): Promise<void> {
    if (bytes < 0 || this.offset + bytes > this.data.length) {
      throw new Error(`Unexpected end of GGUF header (needed ${bytes} bytes)`);
    }
    this.offset += bytes;
  }
}

class FileHandleByteSource implements ByteSource {
  private readonly buffer = Buffer.alloc(FILE_BUFFER_SIZE);
  private bufStart = 0;
  private bufLen = 0;
  private fileOffset = 0;

  constructor(
    private readonly handle: fs.FileHandle,
    private readonly fileSize: number,
  ) {}

  async readExact(bytes: number): Promise<Uint8Array> {
    if (bytes < 0 || this.fileOffset + bytes > this.fileSize) {
      throw new Error(`Unexpected end of GGUF header (needed ${bytes} bytes)`);
    }
    if (bytes === 0) return new Uint8Array(0);

    if (this.bufStart + bytes <= this.bufLen) {
      const view = new Uint8Array(
        this.buffer.subarray(this.bufStart, this.bufStart + bytes),
      );
      this.bufStart += bytes;
      this.fileOffset += bytes;
      return view;
    }

    const out = Buffer.allocUnsafe(bytes);
    let written = 0;

    const bufferedRemaining = this.bufLen - this.bufStart;
    if (bufferedRemaining > 0) {
      this.buffer.copy(out, 0, this.bufStart, this.bufLen);
      written += bufferedRemaining;
      this.fileOffset += bufferedRemaining;
      this.bufStart = 0;
      this.bufLen = 0;
    }

    while (written < bytes) {
      const remaining = bytes - written;
      if (remaining >= FILE_BUFFER_SIZE) {
        const { bytesRead } = await this.handle.read(
          out,
          written,
          remaining,
          this.fileOffset,
        );
        if (bytesRead === 0) {
          throw new Error(`Unexpected EOF reading ${bytes} GGUF bytes`);
        }
        written += bytesRead;
        this.fileOffset += bytesRead;
      } else {
        const { bytesRead } = await this.handle.read(
          this.buffer,
          0,
          FILE_BUFFER_SIZE,
          this.fileOffset,
        );
        if (bytesRead === 0) {
          throw new Error(`Unexpected EOF reading ${bytes} GGUF bytes`);
        }
        this.bufStart = 0;
        this.bufLen = bytesRead;
        const toCopy = Math.min(remaining, bytesRead);
        this.buffer.copy(out, written, 0, toCopy);
        written += toCopy;
        this.bufStart = toCopy;
        this.fileOffset += toCopy;
      }
    }

    return new Uint8Array(out);
  }

  async skip(bytes: number): Promise<void> {
    if (bytes < 0 || this.fileOffset + bytes > this.fileSize) {
      throw new Error(`Unexpected end of GGUF header (needed ${bytes} bytes)`);
    }
    const bufferedRemaining = this.bufLen - this.bufStart;
    if (bytes <= bufferedRemaining) {
      this.bufStart += bytes;
      this.fileOffset += bytes;
      return;
    }
    this.bufStart = 0;
    this.bufLen = 0;
    this.fileOffset += bytes;
  }
}

class GgufReader {
  private readonly decoder = new TextDecoder();

  constructor(private readonly source: ByteSource) {}

  async readMagic(): Promise<void> {
    const magic = await this.source.readExact(4);
    if (magic.length !== 4 || !magic.every((b, i) => b === MAGIC[i]!)) {
      throw new Error("Not a GGUF file: missing 'GGUF' magic");
    }
  }

  async readUInt8(): Promise<number> {
    const bytes = await this.source.readExact(1);
    return bytes[0]!;
  }

  async readInt8(): Promise<number> {
    const v = await this.readUInt8();
    return v < 128 ? v : v - 256;
  }

  async readUInt16LE(): Promise<number> {
    const b = await this.source.readExact(2);
    return b[0]! | (b[1]! << 8);
  }

  async readInt16LE(): Promise<number> {
    const v = await this.readUInt16LE();
    return v >= 0x8000 ? v - 0x10000 : v;
  }

  async readUInt32LE(): Promise<number> {
    const b = await this.source.readExact(4);
    return (
      (b[0]! | (b[1]! << 8) | (b[2]! << 16) | (b[3]! << 24)) >>> 0
    );
  }

  async readInt32LE(): Promise<number> {
    const b = await this.source.readExact(4);
    return (b[0]! | (b[1]! << 8) | (b[2]! << 16) | (b[3]! << 24)) | 0;
  }

  async readUInt64LE(): Promise<number> {
    const low = await this.readUInt32LE();
    const high = await this.readUInt32LE();
    return high * 0x100000000 + low;
  }

  async readInt64LE(): Promise<number> {
    const low = await this.readUInt32LE();
    const high = await this.readUInt32LE();
    let value = high * 0x100000000 + low;
    if (value >= 0x8000000000000000) {
      value -= 0x10000000000000000;
    }
    return value;
  }

  async readFloat32LE(): Promise<number> {
    const b = await this.source.readExact(4);
    return new DataView(b.buffer, b.byteOffset, 4).getFloat32(0, true);
  }

  async readFloat64LE(): Promise<number> {
    const b = await this.source.readExact(8);
    return new DataView(b.buffer, b.byteOffset, 8).getFloat64(0, true);
  }

  async readString(): Promise<string> {
    const length = await this.readUInt64LE();
    const bytes = await this.source.readExact(length);
    return this.decoder.decode(bytes);
  }

  async skipValue(type: number): Promise<void> {
    const fixedSize = FIXED_TYPE_SIZE[type];
    if (fixedSize !== undefined) {
      await this.source.skip(fixedSize);
      return;
    }
    if (type === GgufValueType.STRING) {
      const length = await this.readUInt64LE();
      await this.source.skip(length);
      return;
    }
    if (type === GgufValueType.ARRAY) {
      const elementType = await this.readUInt32LE();
      const count = await this.readUInt64LE();
      const elemSize = FIXED_TYPE_SIZE[elementType];
      if (elemSize !== undefined) {
        await this.source.skip(count * elemSize);
        return;
      }
      for (let i = 0; i < count; i += 1) {
        await this.skipValue(elementType);
      }
      return;
    }
    throw new Error(`Unsupported GGUF value type ${type}`);
  }

  async readValue(type: number): Promise<unknown> {
    switch (type) {
      case GgufValueType.UINT8:
        return this.readUInt8();
      case GgufValueType.INT8:
        return this.readInt8();
      case GgufValueType.UINT16:
        return this.readUInt16LE();
      case GgufValueType.INT16:
        return this.readInt16LE();
      case GgufValueType.UINT32:
        return this.readUInt32LE();
      case GgufValueType.INT32:
        return this.readInt32LE();
      case GgufValueType.FLOAT32:
        return this.readFloat32LE();
      case GgufValueType.BOOL:
        return (await this.readUInt8()) !== 0;
      case GgufValueType.STRING:
        return this.readString();
      case GgufValueType.ARRAY: {
        const elementType = await this.readUInt32LE();
        const count = await this.readUInt64LE();
        const items: unknown[] = [];
        for (let i = 0; i < count; i += 1) {
          items.push(await this.readValue(elementType));
        }
        return items;
      }
      case GgufValueType.UINT64:
        return this.readUInt64LE();
      case GgufValueType.INT64:
        return this.readInt64LE();
      case GgufValueType.FLOAT64:
        return this.readFloat64LE();
      default:
        throw new Error(`Unsupported GGUF value type ${type}`);
    }
  }
}

function isWantedMetadataKey(key: string): boolean {
  return (
    key === "general.name" ||
    key === "general.architecture" ||
    key === "general.context_length" ||
    key === "tokenizer.chat_template" ||
    key.endsWith(".context_length") ||
    key.endsWith(".block_count") ||
    key.endsWith(".expert_count") ||
    key.endsWith(".expert_used_count")
  );
}

async function parseGgufFromSource(
  source: ByteSource,
  skipUnwantedArrays: boolean,
): Promise<GgufMetadata> {
  const reader = new GgufReader(source);
  await reader.readMagic();

  const rawVersion = await reader.readUInt32LE();
  let version: GgufVersion;
  if (rawVersion === 2 || rawVersion === 3) {
    version = rawVersion;
  } else {
    throw new Error(`Unsupported GGUF version ${rawVersion}; expected 2 or 3`);
  }

  const tensorCount = await reader.readUInt64LE();
  const metadataKvCount = await reader.readUInt64LE();

  const values = new Map<string, unknown>();
  for (let i = 0; i < metadataKvCount; i += 1) {
    const key = await reader.readString();
    const type = await reader.readUInt32LE();
    if (skipUnwantedArrays && !isWantedMetadataKey(key)) {
      await reader.skipValue(type);
    } else {
      values.set(key, await reader.readValue(type));
    }
  }

  return {
    version,
    tensorCount,
    metadataKvCount,
    values,
  };
}

/**
 * Streams and parses GGUF v2/v3 metadata headers from disk without loading
 * multi-megabyte tokenizer arrays or tensor weights into memory.
 */
export async function readGgufHeader(filePath: string): Promise<GgufMetadata> {
  const handle = await fs.open(filePath, "r");
  try {
    const { size } = await handle.stat();
    const source = new FileHandleByteSource(handle, Number(size));
    return await parseGgufFromSource(source, true);
  } finally {
    await handle.close();
  }
}

/**
 * Parses a GGUF v2/v3 header from an in-memory byte buffer.
 */
export async function parseGgufHeader(data: Uint8Array): Promise<GgufMetadata> {
  return parseGgufFromSource(new MemoryByteSource(data), false);
}

/**
 * Extracts the model metadata fields used for launch-profile scaffolding from
 * a parsed GGUF header.
 */
export function extractGgufModelInfo(metadata: GgufMetadata): GgufModelInfo {
  const { values } = metadata;
  const name = values.get("general.name");
  const architecture = values.get("general.architecture");

  let contextLength: number | undefined;
  let layerCount: number | undefined;
  let expertCount: number | undefined;
  let activeExpertCount: number | undefined;
  if (typeof architecture === "string") {
    contextLength = toFiniteNumber(values.get(`${architecture}.context_length`));
    layerCount = toFiniteNumber(values.get(`${architecture}.block_count`));
    expertCount = toFiniteNumber(values.get(`${architecture}.expert_count`));
    activeExpertCount = toFiniteNumber(values.get(`${architecture}.expert_used_count`));
  }
  if (contextLength === undefined) {
    contextLength = toFiniteNumber(values.get("general.context_length"));
  }

  const chatTemplate =
    typeof values.get("tokenizer.chat_template") === "string"
      ? (values.get("tokenizer.chat_template") as string)
      : undefined;

  return {
    name: typeof name === "string" ? name : undefined,
    architecture: typeof architecture === "string" ? architecture : undefined,
    contextLength,
    chatTemplate,
    reasoning: reasoningHint(chatTemplate),
    ...(layerCount !== undefined ? { layerCount } : {}),
    ...(expertCount !== undefined ? { expertCount } : {}),
    ...(activeExpertCount !== undefined ? { activeExpertCount } : {}),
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
 * Heuristic: a model supports reasoning when its chat template references
 * thinking or reasoning tokens or tags.
 */
export function reasoningHint(chatTemplate: string | undefined): boolean {
  if (!chatTemplate) return false;
  const lower = chatTemplate.toLowerCase();
  return (
    lower.includes("think") ||
    lower.includes("reasoning") ||
    lower.includes("## thinking") ||
    lower.includes("/think") ||
    lower.includes("<|reasoning|>")
  );
}

/**
 * Derives a filesystem-safe model id from a model name.
 */
export function normalizeModelId(name: string): string {
  return (
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 80) || "model"
  );
}

/**
 * Suggests a profile id for a GGUF model based on `general.name` or its file name.
 */
export function ggufProfileId(filePath: string, name: string | undefined): string {
  const base = path.basename(filePath, ".gguf");
  const fromName = name ? normalizeModelId(name) : "";
  const fromFile = normalizeModelId(base);
  return fromName || fromFile || "model";
}
