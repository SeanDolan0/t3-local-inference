#!/usr/bin/env bun
import path from "node:path";
import { ConfigError, loadConfig, resolveConfigPath } from "./config.ts";
import {
  fetchControlStatus,
  loadControlModel,
  setControlPinned,
  unloadControlModel,
  type ControlStatus,
} from "./daemon/control.ts";
import { startProxyDaemon, type ProxyDaemon } from "./daemon/proxy.ts";
import {
  HARNESS_TARGETS,
  syncHarnesses,
  type HarnessTarget,
  type SyncPaths,
  type SyncResult,
} from "./sync/index.ts";
import { resolveSyncPaths } from "./sync/paths.ts";
import { buildFreshConfig } from "./scan/config.ts";
import { scanModels } from "./scan/index.ts";
import { runDoctor } from "./doctor/doctor.ts";
import { createDoctorDeps, type DoctorDeps } from "./doctor/types.ts";
import {
  createProbeDeps,
  probeEnvironment,
  type ProbeDeps,
} from "./probe/probe.ts";
import { CONFIG_JSON_SCHEMA, validateConfigFile } from "./schema.ts";

export interface CliIo {
  stdout(line: string): void;
  stderr(line: string): void;
}

export interface RunCliOptions {
  /** Injectable Agent Harness config paths, primarily for tests. */
  syncPaths?: Partial<SyncPaths>;
  /** Injectable doctor dependencies, primarily for tests. */
  doctorDeps?: DoctorDeps;
  /** Injectable probe dependencies, primarily for tests. */
  probeDeps?: ProbeDeps;
}

function isDoctorDeps(value: RunCliOptions | DoctorDeps): value is DoctorDeps {
  return "t3SettingsPath" in value && "systemdUnitPath" in value;
}

const DEFAULT_IO: CliIo = {
  stdout: (line) => console.log(line),
  stderr: (line) => console.error(line),
};

const DEFAULT_DAEMON_URL = "http://127.0.0.1:11435";

const HELP_TEXT = `t3-local: On-demand local Inference Server Proxy Daemon for T3 Code

Usage:
  t3-local serve [--config <path>] [--host <host>] [--port <port>]
  t3-local sync [--config <path>] [--only <pi,opencode,omp>] [--dry-run] [--json]
  t3-local scan [--config <path>] [--models-dir <dir>] [--dry-run] [--json]
  t3-local probe [--config <path>] [--models-dir <dir>] [--json]
  t3-local validate [--config <path>] [--json]
  t3-local config schema [--json]
  t3-local setup [--config <path>] [--models-dir <dir>] [--only <pi,opencode,omp>] [--dry-run] [--json]
  t3-local status [--config <path>] [--url <daemonUrl>] [--json]
  t3-local load <model> [--config <path>] [--url <daemonUrl>]
  t3-local unload [--config <path>] [--url <daemonUrl>]
  t3-local pin [--config <path>] [--url <daemonUrl>]
  t3-local unpin [--config <path>] [--url <daemonUrl>]
  t3-local doctor [--config <path>] [--fix] [--json]
  t3-local --help

Options:
  --config <path>     Path to config.yaml (default: ${resolveConfigPath()})
  --url <url>         Proxy Daemon base URL (default: from config, else ${DEFAULT_DAEMON_URL})
  --json              Emit machine-readable JSON
  --host <host>       Override daemon bind host (serve only)
  --port <port>       Override daemon bind port (serve only)
  --only <targets>    Comma-separated sync targets: pi, opencode, omp (sync/setup)
  --models-dir <dir>  Directory to scan for local models (default: ~/.local/share/models)
  --dry-run           Preview sync, scan, or setup changes without writing files
  --fix               Enable doctor automated repairs (provider enable + systemd unit install)
  -h, --help          Show this help message`;

function parseFlagValue(args: string[], index: number, flag: string): string {
  const next = args[index + 1];
  if (!next || next.startsWith("-")) {
    throw new Error(`Missing value for ${flag}`);
  }
  return next;
}

interface ControlArgs {
  configPath?: string;
  url?: string;
  json: boolean;
  positionals: string[];
}

function parseControlArgs(args: string[], allowJson: boolean): ControlArgs {
  let configPath: string | undefined;
  let url: string | undefined;
  let json = false;
  const positionals: string[] = [];

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!;
    if (arg === "--config") {
      configPath = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--url") {
      url = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--json" && allowJson) {
      json = true;
    } else if (arg.startsWith("-")) {
      throw new Error(`Unknown option '${arg}'`);
    } else {
      positionals.push(arg);
    }
  }

  return { configPath, url, json, positionals };
}

async function resolveDaemonUrl(args: ControlArgs): Promise<string> {
  if (args.url !== undefined) {
    return args.url;
  }

  const configPath = args.configPath
    ? path.resolve(args.configPath)
    : resolveConfigPath();
  if (!(await Bun.file(configPath).exists())) {
    return DEFAULT_DAEMON_URL;
  }

  const config = await loadConfig(configPath);
  return `http://${config.daemon.host}:${config.daemon.port}`;
}

function describePinned(status: ControlStatus): string {
  if (!status.pinned) return "no";
  return status.runtimePinned ? "yes (runtime)" : "yes (profile)";
}

function describeIdle(status: ControlStatus): string {
  if (status.idleTimeoutMs <= 0) return "disabled";
  if (status.idleRemainingMs === null) return "not scheduled";
  return `${status.idleRemainingMs}ms remaining of ${status.idleTimeoutMs}ms`;
}

function statusLines(status: ControlStatus): string[] {
  return [
    `State: ${status.state}`,
    `Active Model: ${status.activeProfile ?? "none"}`,
    `Target Model: ${status.targetProfile ?? "none"}`,
    `Pinned: ${describePinned(status)}`,
    `In-flight Requests: ${status.inFlight}`,
    `Queued Requests: ${status.queuedCount}`,
    `Idle Timeout: ${describeIdle(status)}`,
    `Profiles: ${status.profiles.length > 0 ? status.profiles.join(", ") : "none"}`,
  ];
}

function printStatus(io: CliIo, status: ControlStatus): void {
  for (const line of statusLines(status)) {
    io.stdout(line);
  }
}

async function runStatus(args: string[], io: CliIo): Promise<number> {
  const options = parseControlArgs(args, true);
  if (options.positionals.length > 0) {
    throw new Error(`Unexpected argument '${options.positionals[0]}'`);
  }

  const url = await resolveDaemonUrl(options);
  const status = await fetchControlStatus(url);

  if (options.json) {
    io.stdout(JSON.stringify(status, null, 2));
    return 0;
  }

  io.stdout(`Proxy Daemon: ${url}`);
  printStatus(io, status);
  return 0;
}

async function runLoad(args: string[], io: CliIo): Promise<number> {
  const options = parseControlArgs(args, false);
  const [model, ...extra] = options.positionals;
  if (model === undefined) {
    throw new Error("Missing required <model> argument");
  }
  if (extra.length > 0) {
    throw new Error(`Unexpected argument '${extra[0]}'`);
  }

  const url = await resolveDaemonUrl(options);
  const status = await loadControlModel(url, model);
  io.stdout(`Loaded '${model}' on ${url}`);
  printStatus(io, status);
  return 0;
}

async function runUnload(args: string[], io: CliIo): Promise<number> {
  const options = parseControlArgs(args, false);
  if (options.positionals.length > 0) {
    throw new Error(`Unexpected argument '${options.positionals[0]}'`);
  }

  const url = await resolveDaemonUrl(options);
  const status = await unloadControlModel(url);
  io.stdout(`Unloaded active Inference Server on ${url}`);
  printStatus(io, status);
  return 0;
}

async function runPin(args: string[], io: CliIo, pinned: boolean): Promise<number> {
  const options = parseControlArgs(args, false);
  if (options.positionals.length > 0) {
    throw new Error(`Unexpected argument '${options.positionals[0]}'`);
  }

  const url = await resolveDaemonUrl(options);
  const status = await setControlPinned(url, pinned);
  io.stdout(
    `${pinned ? "Pinned" : "Unpinned"} active Inference Server on ${url}`,
  );
  printStatus(io, status);
  return 0;
}

function parseCommandFlags(
  args: string[],
  spec: { valueFlags?: readonly string[]; boolFlags?: readonly string[] },
): {
  configPath?: string;
  values: Record<string, string[]>;
  bools: Set<string>;
} {
  let configPath: string | undefined;
  const values: Record<string, string[]> = {};
  const bools = new Set<string>();
  const allowedValues = new Set(["--config", ...(spec.valueFlags ?? [])]);
  const allowedBools = new Set(spec.boolFlags ?? []);

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!;
    if (allowedValues.has(arg)) {
      const value = parseFlagValue(args, i, arg);
      if (arg === "--config") {
        configPath = value;
      } else {
        (values[arg] ??= []).push(value);
      }
      i += 1;
    } else if (allowedBools.has(arg)) {
      bools.add(arg);
    } else {
      throw new Error(`Unknown option '${arg}'`);
    }
  }

  return { configPath, values, bools };
}

async function runServe(args: string[], io: CliIo): Promise<ProxyDaemon> {
  const { configPath, values } = parseCommandFlags(args, {
    valueFlags: ["--host", "--port"],
  });
  const hostOverride = values["--host"]?.at(-1);
  const rawPort = values["--port"]?.at(-1);
  let portOverride: number | undefined;
  if (rawPort !== undefined) {
    const parsedPort = Number(rawPort);
    if (!Number.isInteger(parsedPort) || parsedPort < 0 || parsedPort > 65535) {
      throw new Error(`Invalid port '${rawPort}'`);
    }
    portOverride = parsedPort;
  }

  const config = await loadConfig(configPath);
  if (hostOverride !== undefined) config.daemon.host = hostOverride;
  if (portOverride !== undefined) config.daemon.port = portOverride;

  const daemon = startProxyDaemon({ config });
  io.stdout(`t3-local Proxy Daemon listening on ${daemon.url}`);
  return daemon;
}

function parseSyncTargets(raw: string): HarnessTarget[] {
  const targets: HarnessTarget[] = [];
  for (const part of raw.split(",")) {
    const target = part.trim();
    if (target === "") continue;
    if (!HARNESS_TARGETS.includes(target as HarnessTarget)) {
      throw new Error(
        `Unknown sync target '${target}'. Valid targets: ${HARNESS_TARGETS.join(", ")}`,
      );
    }
    if (!targets.includes(target as HarnessTarget)) {
      targets.push(target as HarnessTarget);
    }
  }
  if (targets.length === 0) {
    throw new Error("--only requires at least one sync target");
  }
  return targets;
}

function parseOnlyChunks(chunks: string[] | undefined): HarnessTarget[] | undefined {
  if (!chunks) return undefined;
  const only: HarnessTarget[] = [];
  for (const chunk of chunks) {
    for (const target of parseSyncTargets(chunk)) {
      if (!only.includes(target)) only.push(target);
    }
  }
  return only;
}

function createHarnessDetector(options: RunCliOptions): (target: HarnessTarget) => boolean {
  const executablePath =
    options.doctorDeps?.executablePath ??
    options.probeDeps?.executablePath ??
    createDoctorDeps().executablePath;
  return (target) => executablePath(target) !== undefined;
}

async function runSync(
  args: string[],
  io: CliIo,
  options: RunCliOptions,
): Promise<number> {
  const { configPath, values, bools } = parseCommandFlags(args, {
    valueFlags: ["--only"],
    boolFlags: ["--dry-run", "--json"],
  });
  const only = parseOnlyChunks(values["--only"]);
  const dryRun = bools.has("--dry-run");
  const json = bools.has("--json");

  const config = await loadConfig(configPath);
  const results = await syncHarnesses({
    config,
    paths: options.syncPaths,
    only,
    isHarnessInstalled: createHarnessDetector(options),
    dryRun,
  });

  if (json) {
    io.stdout(
      JSON.stringify(
        {
          dryRun,
          results: results.map(({ target, path: targetPath, changed, dryRun: isDry }) => ({
            target,
            path: targetPath,
            changed,
            dryRun: isDry,
          })),
        },
        null,
        2,
      ),
    );
    return 0;
  }

  if (results.length === 0) {
    io.stdout("No installed Agent Harnesses detected; pass --only <pi,opencode,omp> to target one explicitly.");
    return 0;
  }

  for (const result of results) {
    const status = result.dryRun
      ? result.changed
        ? "Would update"
        : "Would leave unchanged"
      : result.changed
        ? "Updated"
        : "Unchanged";
    io.stdout(`${status} ${result.target}: ${result.path}`);
  }

  return 0;
}

async function runScan(args: string[], io: CliIo): Promise<number> {
  const { configPath, values, bools } = parseCommandFlags(args, {
    valueFlags: ["--models-dir"],
    boolFlags: ["--dry-run", "--json"],
  });
  const json = bools.has("--json");

  const result = await scanModels({
    configPath,
    modelsDir: values["--models-dir"]?.at(-1),
    dryRun: bools.has("--dry-run"),
    log: json ? undefined : (line) => io.stdout(line),
  });

  if (json) {
    io.stdout(JSON.stringify(result, null, 2));
    return 0;
  }

  io.stdout(`t3-local scan: scanned ${result.modelsDir}`);
  io.stdout(
    `t3-local scan: discovered ${result.discovered.length} model(s), added ${result.added.length}, skipped ${result.skipped.length}`,
  );
  for (const model of result.discovered) {
    const added = result.added.includes(model);
    const skipped = result.skipped.some((item) => item.model === model);
    const marker = added ? "+" : skipped ? "-" : " ";
    const context = model.contextWindow
      ? `, contextWindow=${model.contextWindow}`
      : "";
    io.stdout(
      `  ${marker} ${model.id} [${model.kind}] ${model.path}${context}`,
    );
  }
  io.stdout(`t3-local scan: wrote=${result.wrote} dryRun=${result.dryRun}`);
  return 0;
}

async function runProbe(
  args: string[],
  io: CliIo,
  options: RunCliOptions,
): Promise<number> {
  const { configPath, values, bools } = parseCommandFlags(args, {
    valueFlags: ["--models-dir"],
    boolFlags: ["--json"],
  });

  const baseDeps = options.probeDeps ?? createProbeDeps();
  const effectiveSyncPaths: SyncPaths = {
    ...resolveSyncPaths(),
    ...baseDeps.syncPaths,
    ...options.syncPaths,
  };
  const effectiveDeps: ProbeDeps = {
    ...baseDeps,
    ...(configPath ? { configPath: path.resolve(configPath) } : {}),
    ...(values["--models-dir"]?.at(-1)
      ? { modelsDirOverride: values["--models-dir"]!.at(-1) }
      : {}),
    syncPaths: effectiveSyncPaths,
  };

  const report = await probeEnvironment(effectiveDeps);
  if (bools.has("--json")) {
    io.stdout(JSON.stringify(report, null, 2));
    return 0;
  }

  const ramTotalGb = (report.hardware.ram.totalBytes / 1024 ** 3).toFixed(1);
  const ramAvailGb = (report.hardware.ram.availableBytes / 1024 ** 3).toFixed(1);
  io.stdout(
    `Hardware: ${report.hardware.cpu.model} (${report.hardware.cpu.threads} threads), RAM ${ramAvailGb}/${ramTotalGb} GiB available`,
  );
  if (report.hardware.gpus.length === 0) {
    io.stdout("GPUs: none detected");
  } else {
    for (const gpu of report.hardware.gpus) {
      io.stdout(
        `GPU ${gpu.index}: ${gpu.name} (${gpu.vramFreeMib}/${gpu.vramTotalMib} MiB free, ${gpu.backend})`,
      );
    }
  }
  io.stdout(
    `Inference Servers: llama-server=${report.inferenceServers.llamaServer.available ? report.inferenceServers.llamaServer.resolvedPath : "missing"}, tabby-api=${report.inferenceServers.tabbyApi.available ? report.inferenceServers.tabbyApi.workingDir : "missing"}`,
  );
  io.stdout(
    `Harnesses: pi=${report.harnesses.pi.installed}, opencode=${report.harnesses.opencode.installed}, omp=${report.harnesses.omp.installed}`,
  );
  io.stdout(
    `Config: ${report.config.path} (exists=${report.config.exists}, valid=${report.config.valid}, profiles=${report.config.profileIds.length})`,
  );
  io.stdout(`Discovered Models (${report.models.length}) in ${report.config.modelsDir}:`);
  for (const model of report.models) {
    const sizeGb = (model.totalBytes / 1024 ** 3).toFixed(2);
    const efforts = model.templateThinkingHints.detectedEfforts?.join(",");
    const hints = efforts ? `, efforts=[${efforts}]` : "";
    io.stdout(`  - ${model.id} [${model.kind}] ${sizeGb} GiB${hints}`);
  }
  return 0;
}

async function runValidate(args: string[], io: CliIo): Promise<number> {
  const { configPath, bools } = parseCommandFlags(args, {
    boolFlags: ["--json"],
  });
  const result = await validateConfigFile(configPath);
  if (bools.has("--json")) {
    io.stdout(JSON.stringify(result, null, 2));
    return result.valid ? 0 : 1;
  }

  if (!result.valid) {
    for (const err of result.errors) {
      io.stderr(`Invalid ${result.configPath}: ${err}`);
    }
    return 1;
  }

  io.stdout(
    `Valid ${result.configPath}: ${result.profileCount} profile(s) (${result.profiles.join(", ")})`,
  );
  for (const warning of result.warnings) {
    io.stdout(`Warning: ${warning}`);
  }
  return 0;
}

async function runConfigCommand(args: string[], io: CliIo): Promise<number> {
  const [subcommand, ...rest] = args;
  if (subcommand === "schema") {
    parseCommandFlags(rest, { boolFlags: ["--json"] });
    io.stdout(JSON.stringify(CONFIG_JSON_SCHEMA, null, 2));
    return 0;
  }
  if (subcommand === "validate") {
    return runValidate(rest, io);
  }
  throw new Error(
    `Unknown config subcommand '${subcommand ?? ""}'. Valid subcommands: schema, validate`,
  );
}

async function runSetup(
  args: string[],
  io: CliIo,
  options: RunCliOptions,
): Promise<number> {
  const { configPath, values, bools } = parseCommandFlags(args, {
    valueFlags: ["--models-dir", "--only"],
    boolFlags: ["--dry-run", "--json"],
  });
  const dryRun = bools.has("--dry-run");
  const json = bools.has("--json");
  const only = parseOnlyChunks(values["--only"]);
  const resolvedConfigPath = configPath
    ? path.resolve(configPath)
    : options.doctorDeps?.configPath ?? resolveConfigPath();

  const scanResult = await scanModels({
    configPath: resolvedConfigPath,
    modelsDir: values["--models-dir"]?.at(-1),
    dryRun,
    log: json ? undefined : (line) => io.stdout(line),
  });

  let syncResults: SyncResult[] = [];
  if (await Bun.file(resolvedConfigPath).exists()) {
    const config = await loadConfig(resolvedConfigPath);
    syncResults = await syncHarnesses({
      config,
      paths: options.syncPaths,
      only,
      isHarnessInstalled: createHarnessDetector(options),
      dryRun,
    });
  } else if (dryRun && scanResult.added.length > 0) {
    const previewConfig = buildFreshConfig(scanResult.modelsDir, scanResult.added);
    syncResults = await syncHarnesses({
      config: previewConfig,
      paths: options.syncPaths,
      only,
      isHarnessInstalled: createHarnessDetector(options),
      dryRun: true,
    });
  }

  const baseDoctorDeps = options.doctorDeps ?? createDoctorDeps();
  const effectiveDoctorDeps: DoctorDeps = {
    ...baseDoctorDeps,
    configPath: resolvedConfigPath,
  };
  const doctorOutcome = await runDoctor(effectiveDoctorDeps, { fix: !dryRun });

  if (json) {
    io.stdout(
      JSON.stringify(
        {
          ok: doctorOutcome.exitCode === 0,
          dryRun,
          scan: scanResult,
          sync: syncResults.map(({ target, path: targetPath, changed, dryRun: isDry }) => ({
            target,
            path: targetPath,
            changed,
            dryRun: isDry,
          })),
          doctor: doctorOutcome,
        },
        null,
        2,
      ),
    );
    return doctorOutcome.exitCode;
  }

  io.stdout(
    `Setup scan: discovered ${scanResult.discovered.length} model(s), added ${scanResult.added.length}`,
  );
  for (const result of syncResults) {
    const verb = result.dryRun
      ? result.changed
        ? "Would update"
        : "Would leave unchanged"
      : result.changed
        ? "Updated"
        : "Unchanged";
    io.stdout(`Setup sync: ${verb} ${result.target} (${result.path})`);
  }
  for (const entry of doctorOutcome.checks) {
    io.stdout(`Setup doctor ${entry.status.toUpperCase()}: ${entry.id}: ${entry.message}`);
  }
  return doctorOutcome.exitCode;
}

async function runDoctorCommand(
  args: string[],
  io: CliIo,
  doctorDeps: DoctorDeps | undefined,
): Promise<number> {
  const { configPath, bools } = parseCommandFlags(args, {
    boolFlags: ["--fix", "--json"],
  });

  const deps = doctorDeps ?? createDoctorDeps();
  const effectiveDeps = configPath ? { ...deps, configPath } : deps;
  const outcome = await runDoctor(effectiveDeps, { fix: bools.has("--fix") });

  if (bools.has("--json")) {
    io.stdout(JSON.stringify(outcome, null, 2));
    return outcome.exitCode;
  }

  for (const entry of outcome.checks) {
    io.stdout(`${entry.status.toUpperCase().padEnd(7)} ${entry.id}: ${entry.message}`);
  }

  if (outcome.fixes) {
    for (const action of outcome.fixes.systemctlActions) {
      io.stdout(`systemctl ${action.join(" ")}`);
    }
  }

  return outcome.exitCode;
}

/**
 * Executes CLI commands; returns an exit code or running ProxyDaemon handle.
 */
export async function runCli(
  argv: string[],
  io: CliIo = DEFAULT_IO,
  optionsOrDoctorDeps: RunCliOptions | DoctorDeps = {},
): Promise<number | ProxyDaemon> {
  const options: RunCliOptions = isDoctorDeps(optionsOrDoctorDeps)
    ? { doctorDeps: optionsOrDoctorDeps }
    : optionsOrDoctorDeps;
  const doctorDeps = options.doctorDeps;
  const [command, ...rest] = argv;

  if (!command || command === "-h" || command === "--help") {
    io.stdout(HELP_TEXT);
    return 0;
  }

  try {
    if (rest.includes("-h") || rest.includes("--help")) {
      io.stdout(HELP_TEXT);
      return 0;
    }
    if (command === "serve") {
      return await runServe(rest, io);
    }
    if (command === "sync") {
      return await runSync(rest, io, options);
    }
    if (command === "scan") {
      return await runScan(rest, io);
    }

    if (command === "probe") {
      return await runProbe(rest, io, options);
    }

    if (command === "validate") {
      return await runValidate(rest, io);
    }

    if (command === "config") {
      return await runConfigCommand(rest, io);
    }

    if (command === "setup") {
      return await runSetup(rest, io, options);
    }

    if (command === "status") {
      return await runStatus(rest, io);
    }

    if (command === "load") {
      return await runLoad(rest, io);
    }

    if (command === "unload") {
      return await runUnload(rest, io);
    }

    if (command === "pin") {
      return await runPin(rest, io, true);
    }

    if (command === "unpin") {
      return await runPin(rest, io, false);
    }

    if (command === "doctor") {
      return await runDoctorCommand(rest, io, doctorDeps);
    }

    io.stderr(`Unknown command '${command}'. Run 't3-local --help' for usage.`);
    return 1;
  } catch (error) {
    const prefix = error instanceof ConfigError ? "Configuration error" : "Error";
    const message = error instanceof Error ? error.message : String(error);
    io.stderr(`${prefix}: ${message}`);
    return 1;
  }
}

if (import.meta.main) {
  const result = await runCli(process.argv.slice(2));
  if (typeof result === "number") {
    process.exit(result);
  }

  const shutdown = async () => {
    await result.stop();
    process.exit(0);
  };

  process.on("SIGINT", () => void shutdown());
  process.on("SIGTERM", () => void shutdown());
}
