import { loadConfig, type T3LocalConfig } from "../config.ts";
import { T3_LOCAL_SERVICE_UNIT_NAME, T3_LOCAL_SYSTEMCTL_NAME } from "./systemd.ts";
import { applyDoctorFixes } from "./fix.ts";
import {
  REQUIRED_DOCTOR_CHECKS,
  type DoctorCheck,
  type DoctorCheckId,
  type DoctorDeps,
  type DoctorOutcome,
} from "./types.ts";

function check(
  id: DoctorCheck["id"],
  status: DoctorCheck["status"],
  message: string,
): DoctorCheck {
  return { id, status, message };
}

async function checkConfigFile(deps: DoctorDeps): Promise<DoctorCheck> {
  try {
    await loadConfig(deps.configPath);
    return check(
      "config",
      "pass",
      `Config file found and parses cleanly at ${deps.configPath}`,
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return check("config", "fail", `Config check failed: ${message}`);
  }
}

async function checkInferenceServerBinaries(
  deps: DoctorDeps,
  config: T3LocalConfig | null,
): Promise<DoctorCheck> {
  if (!config) {
    return check(
      "inference-server",
      "skip",
      "Inference Server check skipped: config could not be loaded",
    );
  }

  const profiles = Object.values(config.profiles);
  const usesLlama =
    profiles.length === 0 ||
    profiles.some((profile) => profile.server === "llama-server");
  const usesTabby = profiles.some((profile) => profile.server === "tabby-api");

  const binaries: Array<{ label: string; binaryPath: string }> = [];
  if (usesLlama) {
    binaries.push({
      label: "llama-server",
      binaryPath: config.servers.llamaServer.binaryPath,
    });
  }
  if (usesTabby && config.servers.tabbyApi) {
    binaries.push({
      label: "tabbyAPI",
      binaryPath: config.servers.tabbyApi.pythonPath,
    });
  }

  const resolved = await Promise.all(
    binaries.map(async (entry) => ({
      ...entry,
      resolvedPath: deps.executablePath(entry.binaryPath),
    })),
  );

  const missing = resolved.filter((entry) => entry.resolvedPath === undefined);
  if (missing.length > 0) {
    const missingList = missing.map((entry) => `${entry.label} (${entry.binaryPath})`).join(", ");
    return check(
      "inference-server",
      "fail",
      `Inference Server executable(s) not found: ${missingList}. Install or point the binary at the configured Inference Server.`,
    );
  }

  const foundList = resolved
    .map((entry) => `${entry.label} -> ${entry.resolvedPath}`)
    .join(", ");
  return check(
    "inference-server",
    "pass",
    `Inference Server executables resolved: ${foundList}`,
  );
}

async function checkHarnessBinaries(deps: DoctorDeps): Promise<DoctorCheck> {
  const harnessNames = ["pi", "opencode", "omp"] as const;
  const found: string[] = [];
  const missing: string[] = [];

  for (const harnessName of harnessNames) {
    const resolvedPath = deps.executablePath(harnessName);
    if (resolvedPath) {
      found.push(`${harnessName} (${resolvedPath})`);
    } else {
      missing.push(harnessName);
    }
  }

  const blockingMissing = missing.filter((name) => name !== "omp");
  if (blockingMissing.length > 0) {
    return check(
      "harness",
      "fail",
      `Agent Harness binary(es) missing from PATH: ${blockingMissing.join(", ")}. Install the missing harness(es) or add them to PATH before using local Models.`,
    );
  }

  if (missing.length > 0) {
    return check(
      "harness",
      "skip",
      `Optional Agent Harness binary(es) not found on PATH: ${missing.join(", ")}`,
    );
  }

  return check("harness", "pass", `Agent Harness binaries found: ${found.join(", ")}`);
}

async function checkT3Settings(deps: DoctorDeps): Promise<DoctorCheck> {
  let raw: string;
  try {
    raw = await Bun.file(deps.t3SettingsPath).text();
  } catch {
    return check(
      "t3-settings",
      "warn",
      `T3 Code settings file not found or unreadable at ${deps.t3SettingsPath}. Run 't3-local doctor --fix' to enable local providers.`,
    );
  }

  let settings: Record<string, unknown> | null = null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
      settings = parsed as Record<string, unknown>;
    }
  } catch {
    return check(
      "t3-settings",
      "warn",
      `T3 Code settings at ${deps.t3SettingsPath} are not valid JSON. Run 't3-local doctor --fix' to rewrite them with local provider enablement.`,
    );
  }

  if (!settings) {
    return check(
      "t3-settings",
      "warn",
      `T3 Code settings at ${deps.t3SettingsPath} must be a JSON object.`,
    );
  }

  const providerInstances = (settings.providerInstances ?? {}) as Record<string, unknown>;
  const pi = providerInstances.pi as Record<string, unknown> | undefined;
  const opencode = providerInstances.opencode as Record<string, unknown> | undefined;

  const problems: string[] = [];
  if (!pi || pi.enabled !== true) {
    problems.push("providerInstances.pi is missing or disabled");
  }
  if (!opencode || opencode.enabled !== true) {
    problems.push("providerInstances.opencode is missing or disabled");
  }

  if (problems.length > 0) {
    return check(
      "t3-settings",
      "warn",
      `T3 Code provider settings need attention: ${problems.join("; ")}. Run 't3-local doctor --fix' to enable local providers.`,
    );
  }

  return check("t3-settings", "pass", "T3 Code provider instances pi and opencode are enabled");
}

async function checkSystemdUnit(deps: DoctorDeps): Promise<DoctorCheck> {
  try {
    const unitFile = Bun.file(deps.systemdUnitPath);
    if (!(await unitFile.exists())) {
      return check(
        "systemd",
        "fail",
        `systemd user unit '${T3_LOCAL_SERVICE_UNIT_NAME}' not found at ${deps.systemdUnitPath}. Run 't3-local doctor --fix' to install it.`,
      );
    }

    const active = await deps.systemctl(["--user", "is-active", T3_LOCAL_SYSTEMCTL_NAME]);
    const enabled = await deps.systemctl(["--user", "is-enabled", T3_LOCAL_SYSTEMCTL_NAME]);

    if (active.ok && active.active) {
      if (enabled.ok && enabled.enabled) {
        return check(
          "systemd",
          "pass",
          `systemd user unit '${T3_LOCAL_SERVICE_UNIT_NAME}' is active and enabled`,
        );
      }
      return check(
        "systemd",
        "warn",
        `systemd user unit '${T3_LOCAL_SERVICE_UNIT_NAME}' is active but not enabled for user startup`,
      );
    }

    return check(
      "systemd",
      "fail",
      `systemd user unit '${T3_LOCAL_SERVICE_UNIT_NAME}' at ${deps.systemdUnitPath} exists but is not active`,
    );
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return check("systemd", "fail", `systemd unit check failed: ${message}`);
  }
}

/**
 * Runs all doctor checks in a fixed order and returns their results.
 */
export async function runDoctorChecks(deps: DoctorDeps): Promise<DoctorCheck[]> {
  const checks: DoctorCheck[] = [await checkConfigFile(deps)];

  const config = await loadConfig(deps.configPath).then(
    (value) => value,
    () => null,
  );
  checks.push(await checkInferenceServerBinaries(deps, config));
  checks.push(await checkHarnessBinaries(deps));
  checks.push(await checkT3Settings(deps));
  checks.push(await checkSystemdUnit(deps));

  return checks;
}

/**
 * Computes the doctor exit code: 0 when all required checks pass, 1 otherwise.
 */
export function computeDoctorExitCode(checks: DoctorCheck[]): number {
  const failedRequired = checks.some(
    (entry) =>
      (REQUIRED_DOCTOR_CHECKS as readonly DoctorCheckId[]).includes(entry.id) &&
      entry.status === "fail",
  );
  return failedRequired ? 1 : 0;
}

/**
 * Runs doctor diagnostics, optionally applying opt-in fixes via `fix: true`.
 * Without `fix`, checks are strictly read-only.
 */
export async function runDoctor(
  deps: DoctorDeps,
  options: { fix?: boolean } = {},
): Promise<DoctorOutcome> {
  const checks = await runDoctorChecks(deps);
  const fixes = options.fix ? await applyDoctorFixes(deps, checks) : null;
  const finalChecks = fixes ? await runDoctorChecks(deps) : checks;
  return {
    checks: finalChecks,
    fixes,
    exitCode: computeDoctorExitCode(finalChecks),
  };
}
