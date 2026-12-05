import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { runCli } from "../src/cli.ts";
import { runDoctor, computeDoctorExitCode } from "../src/doctor/doctor.ts";
import {
  createDoctorDeps,
  type DoctorCheck,
  type DoctorDeps,
  type SystemctlResult,
} from "../src/doctor/types.ts";
import {
  buildSystemdUnit,
  defaultServeCommand,
  T3_LOCAL_SERVICE_UNIT_NAME,
} from "../src/doctor/systemd.ts";
import type { T3LocalConfig } from "../src/config.ts";

const VALID_CONFIG_YAML = `
daemon:
  host: 127.0.0.1
  port: 11435
servers:
  llamaServer:
    binaryPath: /home/seand/.local/bin/llama-server
profiles:
  test-model:
    server: llama-server
    modelPath: /models/test.gguf
`;

function makeTestConfig(binaryPath = "/home/seand/.local/bin/llama-server"): T3LocalConfig {
  return {
    daemon: {
      host: "127.0.0.1",
      port: 0,
      startupTimeoutMs: 5_000,
      idleTimeoutMs: 900_000,
      queueTimeoutMs: 30_000,
      stopGraceMs: 5_000,
    },
    servers: {
      llamaServer: {
        binaryPath,
        host: "127.0.0.1",
        port: 11436,
      },
    },
    profiles: {
      "test-model": {
        id: "test-model",
        server: "llama-server",
        modelPath: "/models/test.gguf",
      },
    },
  };
}

function createFakeExecutablePath(): (candidate: string) => string | undefined {
  const resolve = (candidate: string): string | undefined => {
    const base = candidate.split("/").pop() ?? candidate;
    switch (base) {
      case "llama-server":
        return "/tmp/fake-llama-server";
      case "pi":
        return "/tmp/fake-pi";
      case "opencode":
        return "/tmp/fake-opencode";
      case "omp":
        return "/tmp/fake-omp";
      default:
        return undefined;
    }
  };
  return resolve;
}

interface FakeSystemctlOverrides {
  unitExists?: boolean;
  unitActive?: boolean;
  unitEnabled?: boolean;
}

function createFakeSystemctl(overrides: FakeSystemctlOverrides = {}) {
  const calls: string[][] = [];
  const runner = async (args: string[]): Promise<SystemctlResult> => {
    calls.push([...args]);
    const subcommand = args[1];
    if (subcommand === "is-active") {
      const active = overrides.unitExists === false ? false : (overrides.unitActive ?? false);
      return {
        ok: overrides.unitExists !== false && overrides.unitActive === true,
        active,
        enabled: false,
        stdout: active ? "active\n" : "inactive\n",
        stderr: "",
      };
    }
    if (subcommand === "is-enabled") {
      const enabled = overrides.unitEnabled ?? false;
      return {
        ok: overrides.unitEnabled === true,
        active: false,
        enabled,
        stdout: enabled ? "enabled\n" : "disabled\n",
        stderr: "",
      };
    }
    return { ok: true, active: false, enabled: false, stdout: "", stderr: "" };
  };
  return { runner, calls };
}

function makeDoctorDeps(
  overrides: Partial<DoctorDeps> = {},
): DoctorDeps & { systemctlCalls: string[][] } {
  const { runner, calls } = createFakeSystemctl();
  const deps: DoctorDeps = {
    configPath: "/tmp/t3-local-doctor/config.yaml",
    t3SettingsPath: "/tmp/t3-local-doctor/settings.json",
    systemdUnitPath: "/tmp/t3-local-doctor/t3-local.service",
    executablePath: createFakeExecutablePath(),
    systemctl: runner,
  };
  const merged = { ...deps, ...overrides, systemctl: overrides.systemctl ?? runner };
  return { ...merged, systemctlCalls: calls };
}

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    const fn = cleanupQueue.pop()!;
    await fn();
  }
});

describe("doctor diagnostics", () => {
  test("reports each check, stays read-only without --fix, and exits 1 on required failures", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-doctor-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(configPath, VALID_CONFIG_YAML);

    const settingsPath = path.join(tmpDir, "settings.json");
    const originalSettings = {
      providerInstances: {
        pi: { driver: "pi", enabled: false },
      },
      ui: { theme: "dark" },
    };
    await Bun.write(settingsPath, JSON.stringify(originalSettings, null, 2));

    const systemdUnitPath = path.join(tmpDir, "systemd", "t3-local.service");
    await fs.mkdir(path.dirname(systemdUnitPath), { recursive: true });

    const doctor = makeDoctorDeps({ configPath, t3SettingsPath: settingsPath, systemdUnitPath });
    const outcome = await runDoctor(doctor);

    expect(outcome.checks.map((entry) => entry.id)).toEqual([
      "config",
      "inference-server",
      "harness",
      "t3-settings",
      "systemd",
    ]);
    const byId = Object.fromEntries(
      outcome.checks.map((entry) => [entry.id, entry]),
    ) as Record<string, DoctorCheck>;
    expect(byId["config"]?.status).toBe("pass");
    expect(byId["inference-server"]?.status).toBe("pass");
    expect(byId["harness"]?.status).toBe("pass");
    expect(byId["t3-settings"]?.status).toBe("warn");
    expect(byId["systemd"]?.status).toBe("fail");
    expect(outcome.exitCode).toBe(1);

    // Read-only: T3 Code settings were not mutated and no backup was created.
    const settingsAfter = JSON.parse(await fs.readFile(settingsPath, "utf8")) as {
      providerInstances: { pi: { enabled: boolean } };
      ui?: { theme?: string };
    };
    expect(settingsAfter.providerInstances.pi.enabled).toBe(false);
    expect(settingsAfter.ui?.theme).toBe("dark");

    const entries = await fs.readdir(tmpDir);
    expect(entries.some((entry) => entry.startsWith("settings.json.bak."))).toBe(false);

    // Read-only: missing systemd unit was not written.
    expect(await Bun.file(systemdUnitPath).exists()).toBe(false);
  });

  test("--fix creates a timestamped backup, enables providers, preserves unrelated keys, and installs the systemd unit", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-doctor-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(configPath, VALID_CONFIG_YAML);

    const settingsPath = path.join(tmpDir, "settings.json");
    await Bun.write(
      settingsPath,
      JSON.stringify(
        {
          providerInstances: {
            pi: { driver: "pi", enabled: false },
            opencode: { driver: "opencode", displayName: "OpenCode", enabled: false },
          },
          ui: { theme: "dark" },
        },
        null,
        2,
      ),
    );

    const systemdUnitPath = path.join(tmpDir, "systemd", "t3-local.service");
    await fs.mkdir(path.dirname(systemdUnitPath), { recursive: true });

    const doctor = makeDoctorDeps({
      configPath,
      t3SettingsPath: settingsPath,
      systemdUnitPath,
      systemctl: async () => ({
        ok: true,
        active: true,
        enabled: true,
        stdout: "active\n",
        stderr: "",
      }),
    });
    const outcome = await runDoctor(doctor, { fix: true });

    expect(outcome.fixes).not.toBeNull();
    expect(outcome.fixes?.settingsUpdated).toBe(true);
    expect(outcome.fixes?.settingsBackupPath).not.toBeNull();

    const backupPath = outcome.fixes?.settingsBackupPath ?? "";
    const backupContent = JSON.parse(await fs.readFile(backupPath, "utf8")) as {
      providerInstances: {
        pi: { driver: string; enabled: boolean };
        opencode: { driver: string; enabled: boolean; displayName?: string };
      };
      ui?: { theme?: string };
    };
    expect(backupContent).toEqual({
      providerInstances: {
        pi: { driver: "pi", enabled: false },
        opencode: { driver: "opencode", displayName: "OpenCode", enabled: false },
      },
      ui: { theme: "dark" },
    });

    const updatedSettings = JSON.parse(await fs.readFile(settingsPath, "utf8")) as {
      providerInstances: {
        pi: { driver: string; enabled: boolean };
        opencode: { driver: string; displayName: string; enabled: boolean };
      };
      ui?: { theme?: string };
    };
    expect(updatedSettings.providerInstances.pi).toEqual({
      driver: "pi",
      enabled: true,
    });
    expect(updatedSettings.providerInstances.opencode).toEqual({
      driver: "opencode",
      displayName: "OpenCode",
      enabled: true,
    });
    expect(updatedSettings.ui?.theme).toBe("dark");

    const systemdCheck = outcome.checks.find((entry) => entry.id === "systemd");
    expect(systemdCheck?.status).toBe("pass");
    const settingsCheck = outcome.checks.find((entry) => entry.id === "t3-settings");
    expect(settingsCheck?.status).toBe("pass");
    expect(outcome.exitCode).toBe(0);

    expect(outcome.fixes?.systemdUnitWritten).toBe(true);
    expect(outcome.fixes?.systemctlActions).toContainEqual([
      "--user",
      "daemon-reload",
    ]);
    expect(outcome.fixes?.systemctlActions).toContainEqual([
      "--user",
      "enable",
      "--now",
      T3_LOCAL_SERVICE_UNIT_NAME,
    ]);

    const unitContent = await Bun.file(systemdUnitPath).text();
    expect(unitContent).toContain("ExecStart=");
    expect(unitContent).toContain("[Unit]");
    expect(unitContent).toContain("[Install]");
  });

  test("buildSystemdUnit renders a clean t3-local service unit", () => {
    const unit = buildSystemdUnit({ command: ["/usr/local/bin/t3-local", "serve"] });
    expect(unit).toContain("[Unit]");
    expect(unit).toContain("[Service]");
    expect(unit).toContain("[Install]");
    expect(unit).toContain("ExecStart=/usr/local/bin/t3-local serve");
    expect(unit).toContain("WantedBy=default.target");
  });

  test("defaultServeCommand includes serve for compiled binaries", () => {
    const origArgv1 = process.argv[1];
    try {
      process.argv[1] = "/usr/local/bin/t3-local";
      expect(defaultServeCommand()).toEqual(["/usr/local/bin/t3-local", "serve"]);
      process.argv[1] = "/$bunfs/root/t3-local";
      expect(defaultServeCommand()).toEqual([process.execPath, "serve"]);
    } finally {
      process.argv[1] = origArgv1!;
    }
  });

  test("--fix backs up malformed settings.json before rewriting", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-doctor-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(configPath, VALID_CONFIG_YAML);
    const settingsPath = path.join(tmpDir, "settings.json");
    await Bun.write(settingsPath, "{not valid json");
    const systemdUnitPath = path.join(tmpDir, "systemd", "t3-local.service");
    await fs.mkdir(path.dirname(systemdUnitPath), { recursive: true });

    const doctor = makeDoctorDeps({
      configPath,
      t3SettingsPath: settingsPath,
      systemdUnitPath,
      systemctl: async () => ({
        ok: true,
        active: true,
        enabled: true,
        stdout: "active\n",
        stderr: "",
      }),
    });
    const outcome = await runDoctor(doctor, { fix: true });
    expect(outcome.fixes?.settingsBackupPath).not.toBeNull();
    const backupText = await fs.readFile(outcome.fixes!.settingsBackupPath!, "utf8");
    expect(backupText).toBe("{not valid json");
  });
});

describe("doctor CLI exit codes", () => {
  test("runCli doctor exits 0 when all required checks pass", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-doctor-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(configPath, VALID_CONFIG_YAML);
    const settingsPath = path.join(tmpDir, "settings.json");
    await Bun.write(
      settingsPath,
      JSON.stringify({
        providerInstances: {
          pi: { driver: "pi", enabled: true },
          opencode: { driver: "opencode", displayName: "OpenCode", enabled: true },
        },
      }),
    );
    const systemdUnitPath = path.join(tmpDir, "t3-local.service");
    await Bun.write(systemdUnitPath, "[Unit]\nDescription=T3 Local\n");

    const doctor = makeDoctorDeps({
      configPath,
      t3SettingsPath: settingsPath,
      systemdUnitPath,
      systemctl: async () => ({
        ok: true,
        active: true,
        enabled: true,
        stdout: "active\n",
        stderr: "",
      }),
    });

    const logs: string[] = [];
    const exitCode = await runCli(
      ["doctor", "--config", configPath],
      {
        stdout: (line) => logs.push(line),
        stderr: (line) => logs.push(line),
      },
      doctor,
    );

    expect(exitCode).toBe(0);
    expect(logs.some((line) => line.includes("PASS") && line.includes("systemd"))).toBe(true);
  });

  test("runCli doctor exits 1 when the config check fails", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-doctor-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const doctor = makeDoctorDeps({ configPath: path.join(tmpDir, "missing-config.yaml") });

    const exitCode = await runCli(
      ["doctor", "--config", path.join(tmpDir, "missing-config.yaml")],
      { stdout: () => {}, stderr: () => {} },
      doctor,
    );
    expect(exitCode).toBe(1);
  });

  test("runCli doctor --fix repairs provider settings and exits 0", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-doctor-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(configPath, VALID_CONFIG_YAML);
    const settingsPath = path.join(tmpDir, "settings.json");
    await Bun.write(
      settingsPath,
      JSON.stringify({
        providerInstances: {
          pi: { driver: "pi", enabled: false },
        },
      }),
    );
    const systemdUnitPath = path.join(tmpDir, "t3-local.service");

    const doctor = makeDoctorDeps({
      configPath,
      t3SettingsPath: settingsPath,
      systemdUnitPath,
      systemctl: async () => ({
        ok: true,
        active: true,
        enabled: true,
        stdout: "active\n",
        stderr: "",
      }),
    });

    const exitCode = await runCli(
      ["doctor", "--config", configPath, "--fix"],
      {
        stdout: () => {},
        stderr: () => {},
      },
      doctor,
    );

    expect(exitCode).toBe(0);
    const settingsAfter = JSON.parse(await fs.readFile(settingsPath, "utf8")) as {
      providerInstances: { pi: { enabled: boolean } };
    };
    expect(settingsAfter.providerInstances.pi.enabled).toBe(true);
  });
});

describe("computeDoctorExitCode", () => {
  test("returns 0 when required checks pass and 1 when any required check fails", () => {
    expect(
      computeDoctorExitCode([
        { id: "config", status: "pass", message: "ok" },
        { id: "inference-server", status: "pass", message: "ok" },
        { id: "harness", status: "pass", message: "ok" },
        { id: "t3-settings", status: "warn", message: "ok" },
        { id: "systemd", status: "pass", message: "ok" },
      ]),
    ).toBe(0);

    expect(
      computeDoctorExitCode([
        { id: "config", status: "fail", message: "missing" },
        { id: "inference-server", status: "skip", message: "skipped" },
        { id: "harness", status: "pass", message: "ok" },
        { id: "t3-settings", status: "warn", message: "ok" },
        { id: "systemd", status: "pass", message: "ok" },
      ]),
    ).toBe(1);
  });
});
