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
} from "./sync/index.ts";
import { scanModels } from "./scan/index.ts";
import { runDoctor } from "./doctor/doctor.ts";
import { createDoctorDeps, type DoctorDeps } from "./doctor/types.ts";

export interface CliIo {
  stdout(line: string): void;
  stderr(line: string): void;
}

export interface RunCliOptions {
  /** Injectable Agent Harness config paths, primarily for tests. */
  syncPaths?: Partial<SyncPaths>;
  /** Injectable doctor dependencies, primarily for tests. */
  doctorDeps?: DoctorDeps;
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
  t3-local sync [--config <path>] [--only <pi,opencode,omp>] [--dry-run]
  t3-local scan [--config <path>] [--models-dir <dir>] [--dry-run]
  t3-local status [--config <path>] [--url <daemonUrl>] [--json]
  t3-local load <model> [--config <path>] [--url <daemonUrl>]
  t3-local unload [--config <path>] [--url <daemonUrl>]
  t3-local pin [--config <path>] [--url <daemonUrl>]
  t3-local unpin [--config <path>] [--url <daemonUrl>]
  t3-local doctor [--config <path>] [--fix]
  t3-local --help

Options:
  --config <path>     Path to config.yaml (default: ${resolveConfigPath()})
  --url <url>         Proxy Daemon base URL (default: from config, else ${DEFAULT_DAEMON_URL})
  --json              Emit machine-readable JSON (status only)
  --host <host>       Override daemon bind host (serve only)
  --port <port>       Override daemon bind port (serve only)
  --only <targets>    Comma-separated sync targets: pi, opencode, omp (sync only)
  --models-dir <dir>  Directory to scan for local models (default: ~/.local/share/models)
  --dry-run           Preview sync or scan changes without writing files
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

async function runServe(args: string[], io: CliIo): Promise<ProxyDaemon | number> {
  let configPath: string | undefined;
  let hostOverride: string | undefined;
  let portOverride: number | undefined;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!;
    if (arg === "--config") {
      configPath = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--host") {
      hostOverride = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--port") {
      const rawPort = parseFlagValue(args, i, arg);
      const parsedPort = Number(rawPort);
      if (!Number.isInteger(parsedPort) || parsedPort < 0 || parsedPort > 65535) {
        throw new Error(`Invalid port '${rawPort}'`);
      }
      portOverride = parsedPort;
      i += 1;
    } else if (arg === "-h" || arg === "--help") {
      io.stdout(HELP_TEXT);
      return 0;
    } else {
      throw new Error(`Unknown option '${arg}'`);
    }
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

async function runSync(
  args: string[],
  io: CliIo,
  options: RunCliOptions,
): Promise<number> {
  let configPath: string | undefined;
  let only: HarnessTarget[] | undefined;
  let dryRun = false;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!;
    if (arg === "--config") {
      configPath = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--only") {
      const parsed = parseSyncTargets(parseFlagValue(args, i, arg));
      only = [...(only ?? []), ...parsed.filter((target) => !only?.includes(target))];
      i += 1;
    } else if (arg === "--dry-run") {
      dryRun = true;
    } else if (arg === "-h" || arg === "--help") {
      io.stdout(HELP_TEXT);
      return 0;
    } else {
      throw new Error(`Unknown option '${arg}'`);
    }
  }

  const config = await loadConfig(configPath);
  const results = await syncHarnesses({
    config,
    paths: options.syncPaths,
    only,
    dryRun,
  });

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
  let configPath: string | undefined;
  let modelsDir: string | undefined;
  let dryRun = false;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!;
    if (arg === "--config") {
      configPath = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--models-dir") {
      modelsDir = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--dry-run") {
      dryRun = true;
    } else if (arg === "-h" || arg === "--help") {
      io.stdout(HELP_TEXT);
      return 0;
    } else {
      throw new Error(`Unknown option '${arg}'`);
    }
  }

  const result = await scanModels({
    configPath,
    modelsDir,
    dryRun,
    log: (line) => io.stdout(line),
  });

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

async function runDoctorCommand(
  args: string[],
  io: CliIo,
  doctorDeps: DoctorDeps | undefined,
): Promise<number> {
  let configPath: string | undefined;
  let fix = false;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!;
    if (arg === "--config") {
      configPath = parseFlagValue(args, i, arg);
      i += 1;
    } else if (arg === "--fix") {
      fix = true;
    } else if (arg === "-h" || arg === "--help") {
      io.stdout(HELP_TEXT);
      return 0;
    } else {
      throw new Error(`Unknown option '${arg}'`);
    }
  }

  const deps = doctorDeps ?? createDoctorDeps();
  const effectiveDeps = configPath ? { ...deps, configPath } : deps;
  const outcome = await runDoctor(effectiveDeps, { fix });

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
    if (command === "serve") {
      return await runServe(rest, io);
    }
    if (command === "sync") {
      return await runSync(rest, io, options);
    }
    if (command === "scan") {
      return await runScan(rest, io);
    }

    if (rest.includes("-h") || rest.includes("--help")) {
      io.stdout(HELP_TEXT);
      return 0;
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
