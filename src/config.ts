import os from "node:os";
import path from "node:path";

export type InferenceServerKind = "llama-server" | "tabby-api";

export interface DaemonConfig {
  host: string;
  port: number;
  startupTimeoutMs: number;
  idleTimeoutMs: number;
  queueTimeoutMs: number;
  stopGraceMs: number;
  preloadModel?: string;
}

export interface LlamaServerBinaryConfig {
  binaryPath: string;
  host: string;
  port: number;
}

export interface TabbyApiServerConfig {
  pythonPath: string;
  entryScript: string;
  workingDir: string;
  host: string;
  port: number;
  modelDir?: string;
}

/** Defaults used when `servers.tabbyApi` is omitted from the master config. */
export const TABBY_API_DEFAULTS: Readonly<TabbyApiServerConfig> = {
  pythonPath: path.join(os.homedir(), ".local/opt/exllamav3-venv/bin/python"),
  entryScript: "main.py",
  workingDir: path.join(os.homedir(), ".local/opt/tabbyAPI"),
  host: "127.0.0.1",
  port: 11437,
};

export type LaunchProfileInput = "text" | "image";

export type LaunchProfileApi = "openai-completions" | "openai-responses";

export type ThinkingOffMode =
  | "reasoning_effort"
  | "enable_thinking"
  | "chat_template_kwargs";

export type LlamaReasoningMode = "on" | "off" | "auto";

export interface LaunchProfileThinking {
  mode?: string;
  efforts?: string[];
  defaultLevel?: string;
  effortMap?: Record<string, string>;
  offMode?: ThinkingOffMode;
}

export interface LaunchProfileCompat {
  supportsDeveloperRole?: boolean;
  supportsUsageInStreaming?: boolean;
  supportsReasoningEffort?: boolean;
  reasoningEffortMap?: Record<string, string>;
  reasoningContentField?: string;
}

export interface LaunchProfile {
  id: string;
  server: InferenceServerKind;
  /** Required for llama-server; optional for tabby-api when modelName is set. */
  modelPath?: string;
  alias?: string;
  pin?: boolean;
  name?: string;
  reasoning?: boolean;
  toolCall?: boolean;
  input?: LaunchProfileInput[];
  api?: LaunchProfileApi;
  thinking?: LaunchProfileThinking;
  compat?: LaunchProfileCompat;
  contextWindow?: number;
  maxTokens?: number;
  gpuLayers?: number;
  flashAttn?: "on" | "off" | "auto";
  parallel?: number;
  threads?: number;
  cpuMoe?: boolean;
  moeCacheMib?: number;
  moeCacheCpuShare?: number;
  loadMode?: string;
  lazyMode?: string;
  overrideTensors?: string[];
  cacheRam?: number;
  jinja?: boolean;
  reasoningFormat?: string;
  reasoningMode?: LlamaReasoningMode;
  reasoningBudget?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  minP?: number;
  extraArgs?: string[];

  // tabby-api / EXL3 fields
  modelName?: string;
  modelDir?: string;
  backend?: string;
  maxSeqLen?: number;
  cacheSize?: number;
  cacheMode?: string;
  maxBatchSize?: number;
  gpuSplitAuto?: boolean;
  autosplitReserve?: number[];
  cpuMoeSplitExperts?: number;
  cpuMoeThreads?: number;
  cpuMoePinnedArena?: boolean;
  ngramRam?: boolean;
  chunkSize?: number;
  outputChunking?: boolean;
  warmup?: boolean;
  toolFormat?: string;
  disableAuth?: boolean;
}

export interface T3LocalConfig {
  daemon: DaemonConfig;
  servers: {
    llamaServer: LlamaServerBinaryConfig;
    tabbyApi?: TabbyApiServerConfig;
  };
  profiles: Record<string, LaunchProfile>;
  modelsDir?: string;
}

/** Raised when master YAML configuration is missing, malformed, or invalid. */
export class ConfigError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ConfigError";
  }
}

/**
 * Resolves the master YAML config path from environment overrides or XDG defaults.
 */
export function resolveConfigPath(
  env: Record<string, string | undefined> = process.env,
): string {
  const explicit = env.T3_LOCAL_CONFIG?.trim();
  if (explicit) return path.resolve(explicit);

  const xdgConfig = env.XDG_CONFIG_HOME?.trim();
  const baseDir = xdgConfig
    ? path.resolve(xdgConfig)
    : path.join(env.HOME?.trim() || os.homedir(), ".config");
  return path.join(baseDir, "t3-local", "config.yaml");
}

function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new ConfigError(`${label} must be an object`);
  }
  return value as Record<string, unknown>;
}

function expandHome(value: string): string {
  if (value === "~") return os.homedir();
  if (value.startsWith("~/")) return path.join(os.homedir(), value.slice(2));
  return value;
}

function readOptionalPath(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): string | undefined {
  const value = readOptionalString(obj, key, label);
  return value === undefined ? undefined : expandHome(value);
}

function readOptionalString(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): string | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (typeof value !== "string" || value.trim() === "") {
    throw new ConfigError(`${label}.${key} must be a non-empty string`);
  }
  return value;
}

function readRequiredString(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): string {
  const value = readOptionalString(obj, key, label);
  if (value === undefined) {
    throw new ConfigError(`${label}.${key} is required`);
  }
  return value;
}

function readOptionalNumber(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): number | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new ConfigError(`${label}.${key} must be a finite number`);
  }
  return value;
}

function readPort(
  obj: Record<string, unknown>,
  key: string,
  fallback: number,
  label: string,
): number {
  const value = readOptionalNumber(obj, key, label);
  if (value === undefined) return fallback;
  // Port 0 is allowed so tests can bind an ephemeral OS port.
  if (!Number.isInteger(value) || value < 0 || value > 65535) {
    throw new ConfigError(`${label}.${key} must be an integer between 0 and 65535`);
  }
  return value;
}

function readOptionalBoolean(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): boolean | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (typeof value !== "boolean") {
    throw new ConfigError(`${label}.${key} must be a boolean`);
  }
  return value;
}

function readOptionalStringArray(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): string[] | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
    throw new ConfigError(`${label}.${key} must be an array of strings`);
  }
  return [...value];
}

function readOptionalNumberArray(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): number[] | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  if (
    !Array.isArray(value) ||
    value.some((item) => typeof item !== "number" || !Number.isFinite(item))
  ) {
    throw new ConfigError(`${label}.${key} must be an array of finite numbers`);
  }
  return [...value];
}

function readOptionalStringMap(
  obj: Record<string, unknown>,
  key: string,
  label: string,
): Record<string, string> | undefined {
  const value = obj[key];
  if (value === undefined) return undefined;
  const record = asRecord(value, `${label}.${key}`);
  const result: Record<string, string> = {};
  for (const [entryKey, entryValue] of Object.entries(record)) {
    if (typeof entryValue !== "string") {
      throw new ConfigError(
        `${label}.${key}.${entryKey} must be a string`,
      );
    }
    result[entryKey] = entryValue;
  }
  return result;
}

function parseProfileInput(
  raw: Record<string, unknown>,
  label: string,
): LaunchProfileInput[] | undefined {
  const value = raw.input;
  if (value === undefined) return undefined;
  if (
    !Array.isArray(value) ||
    value.some((item) => item !== "text" && item !== "image")
  ) {
    throw new ConfigError(
      `${label}.input must be an array containing only "text" or "image"`,
    );
  }
  const result: LaunchProfileInput[] = [];
  for (const item of value as LaunchProfileInput[]) {
    if (!result.includes(item)) result.push(item);
  }
  return result;
}

function parseProfileApi(
  raw: Record<string, unknown>,
  label: string,
): LaunchProfileApi | undefined {
  const value = raw.api;
  if (value === undefined) return undefined;
  if (value !== "openai-completions" && value !== "openai-responses") {
    throw new ConfigError(
      `${label}.api must be "openai-completions" or "openai-responses"`,
    );
  }
  return value;
}

function parseProfileThinking(
  raw: Record<string, unknown>,
  label: string,
): LaunchProfileThinking | undefined {
  if (raw.thinking === undefined) return undefined;
  const thinking = asRecord(raw.thinking, `${label}.thinking`);
  const mode = readOptionalString(thinking, "mode", `${label}.thinking`);
  const rawEfforts = readOptionalStringArray(
    thinking,
    "efforts",
    `${label}.thinking`,
  );
  let efforts: string[] | undefined;
  if (rawEfforts !== undefined) {
    efforts = [];
    for (const item of rawEfforts) {
      if (item.trim() === "") {
        throw new ConfigError(
          `${label}.thinking.efforts entries must be non-empty strings`,
        );
      }
      if (!efforts.includes(item)) efforts.push(item);
    }
  }
  const defaultLevel = readOptionalString(
    thinking,
    "defaultLevel",
    `${label}.thinking`,
  );
  const effortMap = readOptionalStringMap(
    thinking,
    "effortMap",
    `${label}.thinking`,
  );
  const offModeRaw = readOptionalString(
    thinking,
    "offMode",
    `${label}.thinking`,
  );
  let offMode: ThinkingOffMode | undefined;
  if (offModeRaw !== undefined) {
    if (
      offModeRaw !== "reasoning_effort" &&
      offModeRaw !== "enable_thinking" &&
      offModeRaw !== "chat_template_kwargs"
    ) {
      throw new ConfigError(
        `${label}.thinking.offMode must be "reasoning_effort", "enable_thinking", or "chat_template_kwargs"`,
      );
    }
    offMode = offModeRaw;
  }
  return {
    ...(mode !== undefined ? { mode } : {}),
    ...(efforts !== undefined ? { efforts } : {}),
    ...(defaultLevel !== undefined ? { defaultLevel } : {}),
    ...(effortMap !== undefined ? { effortMap } : {}),
    ...(offMode !== undefined ? { offMode } : {}),
  };
}

function parseProfileCompat(
  raw: Record<string, unknown>,
  label: string,
): LaunchProfileCompat | undefined {
  if (raw.compat === undefined) return undefined;
  const compat = asRecord(raw.compat, `${label}.compat`);
  const supportsDeveloperRole = readOptionalBoolean(
    compat,
    "supportsDeveloperRole",
    `${label}.compat`,
  );
  const supportsUsageInStreaming = readOptionalBoolean(
    compat,
    "supportsUsageInStreaming",
    `${label}.compat`,
  );
  const supportsReasoningEffort = readOptionalBoolean(
    compat,
    "supportsReasoningEffort",
    `${label}.compat`,
  );
  const reasoningEffortMap = readOptionalStringMap(
    compat,
    "reasoningEffortMap",
    `${label}.compat`,
  );
  const reasoningContentField = readOptionalString(
    compat,
    "reasoningContentField",
    `${label}.compat`,
  );
  return {
    ...(supportsDeveloperRole !== undefined ? { supportsDeveloperRole } : {}),
    ...(supportsUsageInStreaming !== undefined ? { supportsUsageInStreaming } : {}),
    ...(supportsReasoningEffort !== undefined ? { supportsReasoningEffort } : {}),
    ...(reasoningEffortMap !== undefined ? { reasoningEffortMap } : {}),
    ...(reasoningContentField !== undefined ? { reasoningContentField } : {}),
  };
}

function parseFlashAttn(
  raw: Record<string, unknown>,
  label: string,
): LaunchProfile["flashAttn"] {
  const value = raw.flashAttn;
  if (value === undefined) return undefined;
  if (value === "on" || value === "off" || value === "auto") return value;
  throw new ConfigError(`${label}.flashAttn must be "on", "off", or "auto"`);
}

function parseReasoningMode(
  raw: Record<string, unknown>,
  label: string,
): LlamaReasoningMode | undefined {
  const value = raw.reasoningMode;
  if (value === undefined) return undefined;
  if (value === "on" || value === "off" || value === "auto") return value;
  throw new ConfigError(`${label}.reasoningMode must be "on", "off", or "auto"`);
}

function parseReasoningBudget(
  raw: Record<string, unknown>,
  label: string,
): number | undefined {
  const value = readOptionalNumber(raw, "reasoningBudget", label);
  if (value === undefined) return undefined;
  if (!Number.isInteger(value) || value < -1) {
    throw new ConfigError(
      `${label}.reasoningBudget must be an integer greater than or equal to -1`,
    );
  }
  return value;
}

function parseLaunchProfile(id: string, rawValue: unknown): LaunchProfile {
  const label = `profiles.${id}`;
  const raw = asRecord(rawValue, label);
  const server = readRequiredString(raw, "server", label);
  if (server !== "llama-server" && server !== "tabby-api") {
    throw new ConfigError(
      `${label}.server "${server}" is unsupported; expected "llama-server" or "tabby-api"`,
    );
  }

  const modelPath = readOptionalPath(raw, "modelPath", label);
  const modelName = readOptionalString(raw, "modelName", label);
  if (server === "llama-server" && modelPath === undefined) {
    throw new ConfigError(`${label}.modelPath is required for llama-server`);
  }
  if (
    server === "tabby-api" &&
    modelPath === undefined &&
    modelName === undefined
  ) {
    throw new ConfigError(
      `${label}.modelName or ${label}.modelPath is required for tabby-api`,
    );
  }

  return {
    id,
    server,
    modelPath,
    alias: readOptionalString(raw, "alias", label),
    pin: readOptionalBoolean(raw, "pin", label),
    name: readOptionalString(raw, "name", label),
    reasoning: readOptionalBoolean(raw, "reasoning", label),
    toolCall: readOptionalBoolean(raw, "toolCall", label),
    input: parseProfileInput(raw, label) ?? ["text"],
    api: parseProfileApi(raw, label) ?? "openai-completions",
    thinking: parseProfileThinking(raw, label),
    compat: parseProfileCompat(raw, label),
    contextWindow: readOptionalNumber(raw, "contextWindow", label),
    maxTokens: readOptionalNumber(raw, "maxTokens", label),
    gpuLayers: readOptionalNumber(raw, "gpuLayers", label),
    flashAttn: parseFlashAttn(raw, label),
    parallel: readOptionalNumber(raw, "parallel", label),
    threads: readOptionalNumber(raw, "threads", label),
    cpuMoe: readOptionalBoolean(raw, "cpuMoe", label),
    moeCacheMib: readOptionalNumber(raw, "moeCacheMib", label),
    moeCacheCpuShare: readOptionalNumber(raw, "moeCacheCpuShare", label),
    loadMode: readOptionalString(raw, "loadMode", label),
    lazyMode: readOptionalString(raw, "lazyMode", label),
    overrideTensors: readOptionalStringArray(raw, "overrideTensors", label),
    cacheRam: readOptionalNumber(raw, "cacheRam", label),
    jinja: readOptionalBoolean(raw, "jinja", label),
    reasoningFormat: readOptionalString(raw, "reasoningFormat", label),
    reasoningMode: parseReasoningMode(raw, label),
    reasoningBudget: parseReasoningBudget(raw, label),
    temperature: readOptionalNumber(raw, "temperature", label),
    topP: readOptionalNumber(raw, "topP", label),
    topK: readOptionalNumber(raw, "topK", label),
    minP: readOptionalNumber(raw, "minP", label),
    extraArgs: readOptionalStringArray(raw, "extraArgs", label),
    modelName,
    modelDir: readOptionalPath(raw, "modelDir", label),
    backend: readOptionalString(raw, "backend", label),
    maxSeqLen: readOptionalNumber(raw, "maxSeqLen", label),
    cacheSize: readOptionalNumber(raw, "cacheSize", label),
    cacheMode: readOptionalString(raw, "cacheMode", label),
    maxBatchSize: readOptionalNumber(raw, "maxBatchSize", label),
    gpuSplitAuto: readOptionalBoolean(raw, "gpuSplitAuto", label),
    autosplitReserve: readOptionalNumberArray(raw, "autosplitReserve", label),
    cpuMoeSplitExperts: readOptionalNumber(raw, "cpuMoeSplitExperts", label),
    cpuMoeThreads: readOptionalNumber(raw, "cpuMoeThreads", label),
    cpuMoePinnedArena: readOptionalBoolean(raw, "cpuMoePinnedArena", label),
    ngramRam: readOptionalBoolean(raw, "ngramRam", label),
    chunkSize: readOptionalNumber(raw, "chunkSize", label),
    outputChunking: readOptionalBoolean(raw, "outputChunking", label),
    warmup: readOptionalBoolean(raw, "warmup", label),
    toolFormat: readOptionalString(raw, "toolFormat", label),
    disableAuth: readOptionalBoolean(raw, "disableAuth", label),
  };
}

/**
 * Parses and validates the master YAML configuration text.
 */
export function parseConfigYaml(rawYaml: string): T3LocalConfig {
  let parsed: unknown;
  try {
    parsed = Bun.YAML.parse(rawYaml);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new ConfigError(`Failed to parse YAML: ${message}`);
  }

  const root = asRecord(parsed, "config");

  const daemonRaw =
    root.daemon === undefined ? {} : asRecord(root.daemon, "daemon");
  const startupTimeoutMs =
    readOptionalNumber(daemonRaw, "startupTimeoutMs", "daemon") ?? 120_000;
  if (startupTimeoutMs <= 0) {
    throw new ConfigError("daemon.startupTimeoutMs must be greater than 0");
  }

  const idleTimeoutMs =
    readOptionalNumber(daemonRaw, "idleTimeoutMs", "daemon") ?? 900_000;
  if (idleTimeoutMs < 0) {
    throw new ConfigError("daemon.idleTimeoutMs must be 0 or greater");
  }

  const queueTimeoutMs =
    readOptionalNumber(daemonRaw, "queueTimeoutMs", "daemon") ?? 30_000;
  if (queueTimeoutMs <= 0) {
    throw new ConfigError("daemon.queueTimeoutMs must be greater than 0");
  }

  const stopGraceMs =
    readOptionalNumber(daemonRaw, "stopGraceMs", "daemon") ?? 5_000;
  if (stopGraceMs < 0) {
    throw new ConfigError("daemon.stopGraceMs must be 0 or greater");
  }

  const preloadModel = readOptionalString(daemonRaw, "preloadModel", "daemon");

  const daemon: DaemonConfig = {
    host: readOptionalString(daemonRaw, "host", "daemon") ?? "127.0.0.1",
    port: readPort(daemonRaw, "port", 11435, "daemon"),
    startupTimeoutMs,
    idleTimeoutMs,
    queueTimeoutMs,
    stopGraceMs,
    preloadModel,
  };

  const serversRaw =
    root.servers === undefined ? {} : asRecord(root.servers, "servers");
  const llamaRaw =
    serversRaw.llamaServer === undefined
      ? {}
      : asRecord(serversRaw.llamaServer, "servers.llamaServer");

  const llamaServer: LlamaServerBinaryConfig = {
    binaryPath:
      readOptionalPath(llamaRaw, "binaryPath", "servers.llamaServer") ??
      "llama-server",
    host:
      readOptionalString(llamaRaw, "host", "servers.llamaServer") ??
      "127.0.0.1",
    port: readPort(llamaRaw, "port", 11436, "servers.llamaServer"),
  };

  const tabbyRaw =
    serversRaw.tabbyApi === undefined
      ? {}
      : asRecord(serversRaw.tabbyApi, "servers.tabbyApi");

  const tabbyApi: TabbyApiServerConfig = {
    pythonPath:
      readOptionalPath(tabbyRaw, "pythonPath", "servers.tabbyApi") ??
      TABBY_API_DEFAULTS.pythonPath,
    entryScript:
      readOptionalString(tabbyRaw, "entryScript", "servers.tabbyApi") ??
      TABBY_API_DEFAULTS.entryScript,
    workingDir:
      readOptionalPath(tabbyRaw, "workingDir", "servers.tabbyApi") ??
      TABBY_API_DEFAULTS.workingDir,
    host:
      readOptionalString(tabbyRaw, "host", "servers.tabbyApi") ??
      TABBY_API_DEFAULTS.host,
    port: readPort(tabbyRaw, "port", TABBY_API_DEFAULTS.port, "servers.tabbyApi"),
    modelDir: readOptionalPath(tabbyRaw, "modelDir", "servers.tabbyApi"),
  };

  const profilesRaw = asRecord(root.profiles, "profiles");
  const profiles: Record<string, LaunchProfile> = {};
  for (const [id, profileValue] of Object.entries(profilesRaw)) {
    if (id.trim() === "") {
      throw new ConfigError("profiles cannot contain an empty profile key");
    }
    profiles[id] = parseLaunchProfile(id, profileValue);
  }

  if (Object.keys(profiles).length === 0) {
    throw new ConfigError("profiles must define at least one Launch Profile");
  }

  if (
    preloadModel !== undefined &&
    !Object.prototype.hasOwnProperty.call(profiles, preloadModel)
  ) {
    throw new ConfigError(
      `daemon.preloadModel "${preloadModel}" does not match any configured Launch Profile`,
    );
  }

  const modelsDir =
    readOptionalPath(root, "modelsDir", "config") ??
    path.join(os.homedir(), ".local/share/models");

  return {
    daemon,
    servers: { llamaServer, tabbyApi },
    profiles,
    modelsDir,
  };
}

/**
 * Loads and validates the master YAML configuration from disk.
 */
export async function loadConfig(configPath?: string): Promise<T3LocalConfig> {
  const targetPath = configPath ? path.resolve(configPath) : resolveConfigPath();
  const file = Bun.file(targetPath);
  if (!(await file.exists())) {
    throw new ConfigError(`Config file not found at ${targetPath}`);
  }
  const rawYaml = await file.text();
  return parseConfigYaml(rawYaml);
}
