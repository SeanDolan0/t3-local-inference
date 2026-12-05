#!/usr/bin/env bun
import { ConfigError, loadConfig, resolveConfigPath } from "./config.ts";
import { startProxyDaemon, type ProxyDaemon } from "./daemon/proxy.ts";
import {
  HARNESS_TARGETS,
  syncHarnesses,
  type HarnessTarget,
  type SyncPaths,
} from "./sync/index.ts";

export interface CliIo {
  stdout(line: string): void;
  stderr(line: string): void;
}

export interface RunCliOptions {
  /** Injectable Agent Harness config paths, primarily for tests. */
  syncPaths?: Partial<SyncPaths>;
}

const DEFAULT_IO: CliIo = {
  stdout: (line) => console.log(line),
  stderr: (line) => console.error(line),
};

const HELP_TEXT = `t3-local: On-demand local Inference Server Proxy Daemon for T3 Code

Usage:
  t3-local serve [--config <path>] [--host <host>] [--port <port>]
  t3-local sync [--config <path>] [--only <pi,opencode,omp>] [--dry-run]
  t3-local --help

Options:
  --config <path>   Path to config.yaml (default: ${resolveConfigPath()})
  --host <host>     Override daemon bind host
  --port <port>     Override daemon bind port
  --only <targets>  Comma-separated sync targets: pi, opencode, omp
  --dry-run         Show sync changes without writing Agent Harness configs
  -h, --help        Show this help message`;

function parseFlagValue(args: string[], index: number, flag: string): string {
  const next = args[index + 1];
  if (!next || next.startsWith("-")) {
    throw new Error(`Missing value for ${flag}`);
  }
  return next;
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

/**
 * Executes CLI commands; returns an exit code or running ProxyDaemon handle.
 */
export async function runCli(
  argv: string[],
  io: CliIo = DEFAULT_IO,
  options: RunCliOptions = {},
): Promise<number | ProxyDaemon> {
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
