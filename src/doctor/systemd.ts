import type { SystemctlResult, SystemctlRunner } from "./types.ts";

/** Name of the systemd user unit that runs the T3 Local Proxy Daemon. */
export const T3_LOCAL_SERVICE_UNIT_NAME = "t3-local.service";

/** Binary/service name used for `systemctl` invocations. */
export const T3_LOCAL_SYSTEMCTL_NAME = "t3-local";

/** Resolves the default command used to run the Proxy Daemon inside the unit. */
export function defaultServeCommand(): string[] {
  const binEnv = process.env.T3_LOCAL_BIN?.trim();
  if (binEnv) return [binEnv, "serve"];

  const entryArg = process.argv[1];
  if (entryArg?.startsWith("/$bunfs/")) {
    return [process.execPath, "serve"];
  }
  if (entryArg?.endsWith("cli.ts")) {
    // Running from source via Bun: <bun> <src/cli.ts> serve
    return [process.execPath, entryArg, "serve"];
  }
  if (entryArg) {
    // Running the compiled binary: <binary> serve
    return [entryArg, "serve"];
  }

  return [T3_LOCAL_SYSTEMCTL_NAME, "serve"];
}

function formatSystemdArg(arg: string): string {
  return /\s/.test(arg) ? `"${arg.replace(/"/g, '\\"')}"` : arg;
}

/**
 * Builds the contents of the `t3-local.service` systemd user unit.
 */
export function buildSystemdUnit(options: { command?: string[] } = {}): string {
  const command =
    options.command && options.command.length > 0 ? options.command : defaultServeCommand();
  const execStart = command.map(formatSystemdArg).join(" ");
  const lines = [
    "[Unit]",
    "Description=T3 Local Proxy Daemon for T3 Code",
    "After=network.target",
    "",
    "[Service]",
    "Type=simple",
    `ExecStart=${execStart}`,
    "",
    "[Install]",
    "WantedBy=default.target",
    "",
  ];
  return `${lines.join("\n")}\n`;
}

/**
 * Runs a `systemctl` invocation and normalizes the result for doctor checks.
 */
export async function runSystemctl(args: string[]): Promise<SystemctlResult> {
  const proc = Bun.spawnSync({
    cmd: ["systemctl", ...args],
    stdout: "pipe",
    stderr: "pipe",
  });
  const stdout = proc.stdout.toString();
  const stderr = proc.stderr.toString();
  const exitCode = proc.exitCode;
  const ok = exitCode === 0;

  const subcommand = args[1];
  const active = subcommand === "is-active" && ok && stdout.trim() === "active";
  const enabled = subcommand === "is-enabled" && ok && stdout.trim() === "enabled";

  return { ok, active, enabled, stdout, stderr };
}
