import fs from "node:fs/promises";
import { buildSystemdUnit, T3_LOCAL_SERVICE_UNIT_NAME } from "./systemd.ts";
import type {
  DoctorCheck,
  DoctorDeps,
  DoctorFixResult,
} from "./types.ts";

function readSettingsRecord(
  filePath: string,
): Promise<Record<string, unknown> | null> {
  return fs
    .readFile(filePath, "utf8")
    .then((raw) => JSON.parse(raw))
    .then((parsed: unknown) => {
      if (typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)) {
        return parsed as Record<string, unknown>;
      }
      return null;
    })
    .catch(() => null);
}

async function createTimestampedBackup(
  settingsPath: string,
): Promise<string | null> {
  const timestamp = new Date().toISOString().replace(/[:.]/g, "-");
  const backupPath = `${settingsPath}.bak.${timestamp}`;
  await fs.copyFile(settingsPath, backupPath);
  return backupPath;
}

async function fixT3Settings(
  deps: DoctorDeps,
): Promise<{ backupPath: string | null; updated: boolean }> {
  const fileExists = await Bun.file(deps.t3SettingsPath).exists();
  const backupPath = fileExists
    ? await createTimestampedBackup(deps.t3SettingsPath)
    : null;
  const existing = await readSettingsRecord(deps.t3SettingsPath);

  const providerInstances: Record<string, unknown> = {
    ...((existing?.providerInstances as Record<string, unknown> | undefined) ?? {}),
  };
  if (deps.executablePath("pi") !== undefined) {
    providerInstances.pi = {
      ...((providerInstances.pi as Record<string, unknown> | undefined) ?? {}),
      driver: "pi",
      enabled: true,
    };
  }
  if (deps.executablePath("opencode") !== undefined) {
    providerInstances.opencode = {
      ...((providerInstances.opencode as Record<string, unknown> | undefined) ?? {}),
      driver: "opencode",
      displayName: "OpenCode",
      enabled: true,
    };
  }

  const updated = { ...(existing ?? {}), providerInstances };
  await Bun.write(deps.t3SettingsPath, `${JSON.stringify(updated, null, 2)}\n`);

  return { backupPath, updated: true };
}

async function installSystemdUnit(
  deps: DoctorDeps,
  fixResult: DoctorFixResult,
): Promise<void> {
  const unitExisted = await Bun.file(deps.systemdUnitPath).exists();
  await Bun.write(deps.systemdUnitPath, buildSystemdUnit());
  fixResult.systemdUnitWritten = true;

  await deps.systemctl(["--user", "daemon-reload"]);
  fixResult.systemctlActions.push(["--user", "daemon-reload"]);

  const enableNow = await deps.systemctl([
    "--user",
    "enable",
    "--now",
    T3_LOCAL_SERVICE_UNIT_NAME,
  ]);
  fixResult.systemctlActions.push(["--user", "enable", "--now", T3_LOCAL_SERVICE_UNIT_NAME]);
  if (unitExisted) {
    await deps.systemctl(["--user", "restart", T3_LOCAL_SERVICE_UNIT_NAME]);
    fixResult.systemctlActions.push(["--user", "restart", T3_LOCAL_SERVICE_UNIT_NAME]);
  }
  if (!enableNow.ok) {
    fixResult.systemdUnitWritten = false;
  }
}

/**
 * Applies opt-in doctor fixes: timestamped backup plus provider enablement in
 * T3 Code settings, and systemd user unit installation/enablement. Only mutates
 * state for checks that reported a fixable problem, and only when requested.
 */
export async function applyDoctorFixes(
  deps: DoctorDeps,
  checks: DoctorCheck[],
): Promise<DoctorFixResult> {
  const fixResult: DoctorFixResult = {
    settingsBackupPath: null,
    settingsUpdated: false,
    systemdUnitWritten: false,
    systemctlActions: [],
  };

  const settingsCheck = checks.find((entry) => entry.id === "t3-settings");
  if (settingsCheck && settingsCheck.status === "warn") {
    const outcome = await fixT3Settings(deps);
    fixResult.settingsBackupPath = outcome.backupPath;
    fixResult.settingsUpdated = outcome.updated;
  }

  const systemdCheck = checks.find((entry) => entry.id === "systemd");
  if (systemdCheck && systemdCheck.status !== "pass") {
    await installSystemdUnit(deps, fixResult);
  }

  return fixResult;
}

