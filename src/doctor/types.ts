import os from "node:os";
import path from "node:path";
import { existsSync } from "node:fs";
import { resolveConfigPath } from "../config.ts";
import { runSystemctl } from "./systemd.ts";

export type DoctorCheckId =
  | "config"
  | "inference-server"
  | "harness"
  | "t3-settings"
  | "systemd";

export type DoctorCheckStatus = "pass" | "fail" | "warn" | "skip";

export interface DoctorCheck {
  id: DoctorCheckId;
  status: DoctorCheckStatus;
  message: string;
}

export interface SystemctlResult {
  ok: boolean;
  active: boolean;
  enabled: boolean;
  stdout: string;
  stderr: string;
}

export type SystemctlRunner = (args: string[]) => Promise<SystemctlResult>;

export interface DoctorDeps {
  /** Path to the master YAML configuration file. */
  configPath: string;
  /** Path to the T3 Code user settings file. */
  t3SettingsPath: string;
  /** Path to the systemd user unit file. */
  systemdUnitPath: string;
  /** Resolves a binary name or configured absolute binary path to an executable. */
  executablePath: (candidate: string) => string | undefined;
  /** Runs `systemctl` invocations (injected for tests). */
  systemctl: SystemctlRunner;
}

export interface DoctorFixResult {
  settingsBackupPath: string | null;
  settingsUpdated: boolean;
  systemdUnitWritten: boolean;
  systemctlActions: string[][];
}

export interface DoctorOutcome {
  checks: DoctorCheck[];
  fixes: DoctorFixResult | null;
  exitCode: number;
}

/** Checks whose failure produces a non-zero `t3-local doctor` exit code. */
export const REQUIRED_DOCTOR_CHECKS: readonly DoctorCheckId[] = [
  "config",
  "inference-server",
  "harness",
  "systemd",
];

/** Default T3 Code user settings location. */
export function defaultT3SettingsPath(): string {
  return path.join(os.homedir(), ".t3", "userdata", "settings.json");
}

/** Default systemd user unit location. */
export function defaultSystemdUnitPath(): string {
  return path.join(os.homedir(), ".config", "systemd", "user", "t3-local.service");
}

function defaultExecutablePath(candidate: string): string | undefined {
  const trimmed = candidate.trim();
  const viaPath = Bun.which(trimmed);
  if (viaPath) return viaPath;
  if (trimmed !== "" && path.isAbsolute(trimmed) && existsSync(trimmed)) {
    return path.resolve(trimmed);
  }
  return undefined;
}

/**
 * Builds a DoctorDeps with production defaults and injectable overrides,
 * primarily for tests.
 */
export function createDoctorDeps(overrides: Partial<DoctorDeps> = {}): DoctorDeps {
  return {
    configPath: overrides.configPath ?? resolveConfigPath(),
    t3SettingsPath: overrides.t3SettingsPath ?? defaultT3SettingsPath(),
    systemdUnitPath: overrides.systemdUnitPath ?? defaultSystemdUnitPath(),
    executablePath: overrides.executablePath ?? defaultExecutablePath,
    systemctl: overrides.systemctl ?? runSystemctl,
  };
}
