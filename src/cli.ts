#!/usr/bin/env bun
import { ConfigError, loadConfig, resolveConfigPath } from "./config.ts";
import { startProxyDaemon, type ProxyDaemon } from "./daemon/proxy.ts";
import { scanModels } from "./scan/index.ts";

export interface CliIo {
  stdout(line: string): void;
  stderr(line: string): void;
}

const DEFAULT_IO: CliIo = {
  stdout: (line) => console.log(line),
  stderr: (line) => console.error(line),
};

const HELP_TEXT = `t3-local: On-demand local Inference Server Proxy Daemon for T3 Code

Usage:
  t3-local serve [--config <path>] [--host <host>] [--port <port>]
  t3-local scan [--config <path>] [--models-dir <dir>] [--dry-run]
  t3-local --help

Options:
  --config <path>     Path to config.yaml (default: ${resolveConfigPath()})
  --host <host>       Override daemon bind host
  --port <port>       Override daemon bind port
  --models-dir <dir>  Directory to scan for local models (default: ~/.local/share/models)
  --dry-run           Report what would be added without writing config.yaml
  -h, --help          Show this help message`;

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

/**
 * Executes CLI commands; returns an exit code or running ProxyDaemon handle.
 */
export async function runCli(
  argv: string[],
  io: CliIo = DEFAULT_IO,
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
    if (command === "scan") {
      return await runScan(rest, io);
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
