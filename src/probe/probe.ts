import fs from "node:fs/promises";
import { existsSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  loadConfig,
  resolveConfigPath,
  TABBY_API_DEFAULTS,
  type T3LocalConfig,
} from "../config.ts";
import {
  createDoctorDeps,
  defaultSystemdUnitPath,
  defaultT3SettingsPath,
  type SystemctlRunner,
} from "../doctor/types.ts";
import { T3_LOCAL_SYSTEMCTL_NAME, runSystemctl } from "../doctor/systemd.ts";
import { findModels } from "../scan/finder.ts";
import { resolveModelsDir } from "../scan/config.ts";
import { extractGgufModelInfo, readGgufHeader } from "../scan/gguf.ts";
import { readHfConfig } from "../scan/hf.ts";
import type { DiscoveredModel } from "../scan/types.ts";
import { resolveSyncPaths } from "../sync/paths.ts";
import type { SyncPaths } from "../sync/types.ts";

export interface GpuProbeInfo {
  index: number;
  name: string;
  vramTotalMib: number;
  vramFreeMib: number;
  driverVersion?: string;
  backend: "cuda" | "rocm" | "unknown";
}

export interface TemplateThinkingHints {
  hasChatTemplate: boolean;
  supportsReasoningEffort: boolean;
  supportsEnableThinking: boolean;
  detectedEfforts?: string[];
}

export interface ProbedModelInfo extends DiscoveredModel {
  totalBytes: number;
  layerCount?: number;
  expertCount?: number;
  activeExpertCount?: number;
  bitsPerWeight?: number;
  templateThinkingHints: TemplateThinkingHints;
}

export interface ProbeReport {
  hardware: {
    gpus: GpuProbeInfo[];
    ram: {
      totalBytes: number;
      availableBytes: number;
    };
    cpu: {
      model: string;
      cores: number;
      threads: number;
    };
  };
  inferenceServers: {
    llamaServer: {
      configuredPath: string;
      resolvedPath: string | null;
      available: boolean;
      version?: string;
    };
    tabbyApi: {
      pythonPath: string;
      pythonResolvedPath: string | null;
      pythonAvailable: boolean;
      workingDir: string;
      entryScriptPath: string;
      entryScriptExists: boolean;
      available: boolean;
    };
  };
  harnesses: {
    pi: { installed: boolean; path: string | null; configPath: string; configExists: boolean };
    opencode: { installed: boolean; path: string | null; configPath: string; configExists: boolean };
    omp: { installed: boolean; path: string | null; configPath: string; configExists: boolean };
    t3Settings: {
      path: string;
      exists: boolean;
      enabledHarnesses: string[];
    };
  };
  systemd: {
    unitPath: string;
    unitExists: boolean;
    active: boolean;
    enabled: boolean;
  };
  config: {
    path: string;
    exists: boolean;
    valid: boolean;
    error?: string;
    modelsDir: string;
    profileIds: string[];
  };
  models: ProbedModelInfo[];
}

export interface CommandOutput {
  ok: boolean;
  stdout: string;
  stderr: string;
}

export interface ProbeDeps {
  configPath: string;
  t3SettingsPath: string;
  systemdUnitPath: string;
  syncPaths: SyncPaths;
  modelsDirOverride?: string;
  executablePath: (candidate: string) => string | undefined;
  runCommand: (cmd: string[]) => Promise<CommandOutput>;
  systemctl: SystemctlRunner;
  readProcMeminfo: () => Promise<string | null>;
  cpuInfo: () => { model: string; cores: number; threads: number };
}

async function defaultRunCommand(cmd: string[]): Promise<CommandOutput> {
  try {
    const proc = Bun.spawnSync({
      cmd,
      stdout: "pipe",
      stderr: "pipe",
    });
    return {
      ok: proc.exitCode === 0,
      stdout: proc.stdout.toString(),
      stderr: proc.stderr.toString(),
    };
  } catch (error) {
    return {
      ok: false,
      stdout: "",
      stderr: error instanceof Error ? error.message : String(error),
    };
  }
}

async function defaultReadProcMeminfo(): Promise<string | null> {
  try {
    return await fs.readFile("/proc/meminfo", "utf8");
  } catch {
    return null;
  }
}

function defaultCpuInfo(): { model: string; cores: number; threads: number } {
  const cpus = os.cpus();
  const model = cpus[0]?.model?.trim() || "unknown";
  const threads = cpus.length || 1;
  return {
    model,
    cores: threads,
    threads,
  };
}

export function createProbeDeps(overrides: Partial<ProbeDeps> = {}): ProbeDeps {
  const doctorDefaults = createDoctorDeps();
  return {
    configPath: overrides.configPath ?? resolveConfigPath(),
    t3SettingsPath: overrides.t3SettingsPath ?? defaultT3SettingsPath(),
    systemdUnitPath: overrides.systemdUnitPath ?? defaultSystemdUnitPath(),
    syncPaths: overrides.syncPaths ?? resolveSyncPaths(),
    modelsDirOverride: overrides.modelsDirOverride,
    executablePath: overrides.executablePath ?? doctorDefaults.executablePath,
    runCommand: overrides.runCommand ?? defaultRunCommand,
    systemctl: overrides.systemctl ?? runSystemctl,
    readProcMeminfo: overrides.readProcMeminfo ?? defaultReadProcMeminfo,
    cpuInfo: overrides.cpuInfo ?? defaultCpuInfo,
  };
}

/**
 * Extracts Thinking Level clues from a Jinja chat template without executing it.
 */
export function extractTemplateThinkingHints(
  chatTemplate: string | undefined,
): TemplateThinkingHints {
  if (!chatTemplate) {
    return {
      hasChatTemplate: false,
      supportsReasoningEffort: false,
      supportsEnableThinking: false,
    };
  }

  const supportsReasoningEffort = /\breasoning_effort\b/.test(chatTemplate);
  const supportsEnableThinking = /\benable_thinking\b/.test(chatTemplate);
  const detected: string[] = [];

  const listRegex =
    /reasoning_effort\s+(?:not\s+)?in\s*[\(\[]\s*([^)\]]+)[\)\]]/g;
  for (const match of chatTemplate.matchAll(listRegex)) {
    const inner = match[1] ?? "";
    for (const tokenMatch of inner.matchAll(/['"]([a-zA-Z0-9_-]+)['"]/g)) {
      const value = tokenMatch[1]!;
      if (!detected.includes(value)) detected.push(value);
    }
  }

  const eqRegex = /reasoning_effort\s*[!=]=\s*['"]([a-zA-Z0-9_-]+)['"]/g;
  for (const match of chatTemplate.matchAll(eqRegex)) {
    const value = match[1]!;
    if (!detected.includes(value)) detected.push(value);
  }

  return {
    hasChatTemplate: true,
    supportsReasoningEffort,
    supportsEnableThinking,
    ...(detected.length > 0 ? { detectedEfforts: detected } : {}),
  };
}

function parseProcMeminfo(raw: string | null): {
  totalBytes: number;
  availableBytes: number;
} {
  if (!raw) {
    return { totalBytes: os.totalmem(), availableBytes: os.freemem() };
  }
  const matchKb = (key: string): number | undefined => {
    const match = raw.match(new RegExp(`^${key}:\\s+(\\d+)\\s+kB$`, "m"));
    return match ? Number(match[1]) * 1024 : undefined;
  };
  const totalBytes = matchKb("MemTotal") ?? os.totalmem();
  const availableBytes =
    matchKb("MemAvailable") ?? matchKb("MemFree") ?? os.freemem();
  return { totalBytes, availableBytes };
}

async function probeGpus(deps: ProbeDeps): Promise<GpuProbeInfo[]> {
  if (deps.executablePath("nvidia-smi")) {
    const nvidia = await deps.runCommand([
      "nvidia-smi",
      "--query-gpu=index,name,memory.total,memory.free,driver_version",
      "--format=csv,noheader,nounits",
    ]);
    if (nvidia.ok && nvidia.stdout.trim() !== "") {
      const gpus: GpuProbeInfo[] = [];
      for (const line of nvidia.stdout.trim().split(/\r?\n/)) {
        const parts = line.split(",").map((part) => part.trim());
        if (parts.length < 4) continue;
        const index = Number(parts[0]);
        const vramTotalMib = Number(parts[2]);
        const vramFreeMib = Number(parts[3]);
        if (
          !Number.isFinite(index) ||
          !Number.isFinite(vramTotalMib) ||
          !Number.isFinite(vramFreeMib)
        ) {
          continue;
        }
        gpus.push({
          index,
          name: parts[1] ?? "NVIDIA GPU",
          vramTotalMib,
          vramFreeMib,
          ...(parts[4] ? { driverVersion: parts[4] } : {}),
          backend: "cuda",
        });
      }
      if (gpus.length > 0) return gpus;
    }
  }

  return [];
}

const SHARD_PREFIX_REGEX = /^(.+)-00001-of-0000(\d+)\.gguf$/;

async function computeGgufTotalBytes(filePath: string): Promise<number> {
  const dir = path.dirname(filePath);
  const base = path.basename(filePath);
  const match = base.match(SHARD_PREFIX_REGEX);
  if (!match) {
    const stat = await fs.stat(filePath).catch(() => null);
    return stat?.size ?? 0;
  }

  const prefix = match[1]!;
  const totalStr = match[2]!;
  const shardPattern = new RegExp(
    `^${prefix.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}-0000\\d+-of-0000${totalStr}\\.gguf$`,
  );
  const entries = await fs.readdir(dir).catch(() => [] as string[]);
  let total = 0;
  for (const entry of entries) {
    if (!shardPattern.test(entry)) continue;
    const stat = await fs.stat(path.join(dir, entry)).catch(() => null);
    total += stat?.size ?? 0;
  }
  return total;
}

async function computeDirectoryWeightsBytes(modelDir: string): Promise<number> {
  const entries = await fs.readdir(modelDir, { withFileTypes: true }).catch(() => []);
  let total = 0;
  for (const entry of entries) {
    if (!entry.isFile() || !entry.name.endsWith(".safetensors")) continue;
    const stat = await fs.stat(path.join(modelDir, entry.name)).catch(() => null);
    total += stat?.size ?? 0;
  }
  return total;
}

async function probeModelDetails(
  model: DiscoveredModel,
): Promise<ProbedModelInfo> {
  if (model.kind === "gguf") {
    const totalBytes = await computeGgufTotalBytes(model.path);
    const meta = await readGgufHeader(model.path).catch(() => null);
    const info = meta ? extractGgufModelInfo(meta) : null;
    return {
      ...model,
      totalBytes,
      ...(info?.layerCount !== undefined ? { layerCount: info.layerCount } : {}),
      ...(info?.expertCount !== undefined ? { expertCount: info.expertCount } : {}),
      ...(info?.activeExpertCount !== undefined
        ? { activeExpertCount: info.activeExpertCount }
        : {}),
      templateThinkingHints: extractTemplateThinkingHints(info?.chatTemplate),
    };
  }

  const [totalBytes, hf] = await Promise.all([
    computeDirectoryWeightsBytes(model.path),
    readHfConfig(model.path),
  ]);
  return {
    ...model,
    totalBytes,
    ...(hf.layerCount !== undefined ? { layerCount: hf.layerCount } : {}),
    ...(hf.expertCount !== undefined ? { expertCount: hf.expertCount } : {}),
    ...(hf.activeExpertCount !== undefined
      ? { activeExpertCount: hf.activeExpertCount }
      : {}),
    ...(hf.bitsPerWeight !== undefined
      ? { bitsPerWeight: hf.bitsPerWeight }
      : {}),
    templateThinkingHints: extractTemplateThinkingHints(hf.chatTemplate),
  };
}

async function readT3SettingsSummary(
  t3SettingsPath: string,
): Promise<{ exists: boolean; enabledHarnesses: string[] }> {
  try {
    const raw = await fs.readFile(t3SettingsPath, "utf8");
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const instances = (parsed.providerInstances ?? {}) as Record<string, unknown>;
    const enabledHarnesses = Object.entries(instances)
      .filter(([, cfg]) => {
        if (typeof cfg !== "object" || cfg === null) return false;
        return (cfg as Record<string, unknown>).enabled === true;
      })
      .map(([name]) => name);
    return { exists: true, enabledHarnesses };
  } catch {
    return { exists: existsSync(t3SettingsPath), enabledHarnesses: [] };
  }
}

/**
 * Inspects local hardware, Inference Servers, Agent Harnesses, systemd status,
 * master configuration, and discovered models without loading weights.
 */
export async function probeEnvironment(
  deps: ProbeDeps = createProbeDeps(),
): Promise<ProbeReport> {
  const configExists = existsSync(deps.configPath);
  let loadedConfig: T3LocalConfig | undefined;
  let configValid = false;
  let configError: string | undefined;

  if (configExists) {
    try {
      loadedConfig = await loadConfig(deps.configPath);
      configValid = true;
    } catch (error) {
      configError = error instanceof Error ? error.message : String(error);
    }
  }

  const modelsDir = resolveModelsDir(deps.modelsDirOverride, loadedConfig);
  const llamaConfigured =
    loadedConfig?.servers.llamaServer.binaryPath ?? "llama-server";
  const llamaResolved = deps.executablePath(llamaConfigured) ?? null;

  let llamaVersion: string | undefined;
  if (llamaResolved) {
    const ver = await deps.runCommand([llamaResolved, "--version"]);
    const firstLine = (ver.stdout || ver.stderr).trim().split(/\r?\n/)[0]?.trim();
    if (firstLine) llamaVersion = firstLine;
  }

  const tabbyCfg = loadedConfig?.servers.tabbyApi ?? TABBY_API_DEFAULTS;
  const tabbyPythonResolved = deps.executablePath(tabbyCfg.pythonPath) ?? null;
  const entryScriptPath = path.resolve(tabbyCfg.workingDir, tabbyCfg.entryScript);
  const entryScriptExists = existsSync(entryScriptPath);

  const [gpus, meminfoRaw, t3Settings, systemdActive, systemdEnabled, discovered] =
    await Promise.all([
      probeGpus(deps),
      deps.readProcMeminfo(),
      readT3SettingsSummary(deps.t3SettingsPath),
      deps.systemctl(["--user", "is-active", T3_LOCAL_SYSTEMCTL_NAME]),
      deps.systemctl(["--user", "is-enabled", T3_LOCAL_SYSTEMCTL_NAME]),
      findModels(modelsDir),
    ]);

  const models = await Promise.all(discovered.map(probeModelDetails));

  const piPath = deps.executablePath("pi") ?? null;
  const opencodePath = deps.executablePath("opencode") ?? null;
  const ompPath = deps.executablePath("omp") ?? null;

  return {
    hardware: {
      gpus,
      ram: parseProcMeminfo(meminfoRaw),
      cpu: deps.cpuInfo(),
    },
    inferenceServers: {
      llamaServer: {
        configuredPath: llamaConfigured,
        resolvedPath: llamaResolved,
        available: llamaResolved !== null,
        ...(llamaVersion !== undefined ? { version: llamaVersion } : {}),
      },
      tabbyApi: {
        pythonPath: tabbyCfg.pythonPath,
        pythonResolvedPath: tabbyPythonResolved,
        pythonAvailable: tabbyPythonResolved !== null,
        workingDir: tabbyCfg.workingDir,
        entryScriptPath,
        entryScriptExists,
        available: tabbyPythonResolved !== null && entryScriptExists,
      },
    },
    harnesses: {
      pi: {
        installed: piPath !== null,
        path: piPath,
        configPath: deps.syncPaths.pi,
        configExists: existsSync(deps.syncPaths.pi),
      },
      opencode: {
        installed: opencodePath !== null,
        path: opencodePath,
        configPath: deps.syncPaths.opencode,
        configExists: existsSync(deps.syncPaths.opencode),
      },
      omp: {
        installed: ompPath !== null,
        path: ompPath,
        configPath: deps.syncPaths.omp,
        configExists: existsSync(deps.syncPaths.omp),
      },
      t3Settings: {
        path: deps.t3SettingsPath,
        ...t3Settings,
      },
    },
    systemd: {
      unitPath: deps.systemdUnitPath,
      unitExists: existsSync(deps.systemdUnitPath),
      active: systemdActive.ok && systemdActive.active,
      enabled: systemdEnabled.ok && systemdEnabled.enabled,
    },
    config: {
      path: deps.configPath,
      exists: configExists,
      valid: configValid,
      ...(configError !== undefined ? { error: configError } : {}),
      modelsDir,
      profileIds: loadedConfig ? Object.keys(loadedConfig.profiles) : [],
    },
    models,
  };
}
