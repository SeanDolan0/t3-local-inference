import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { runCli } from "../src/cli.ts";
import { runDoctor } from "../src/doctor/doctor.ts";
import type { DoctorDeps } from "../src/doctor/types.ts";
import { extractTemplateThinkingHints, probeEnvironment, type ProbeDeps } from "../src/probe/probe.ts";
import { CONFIG_JSON_SCHEMA, validateConfigFile } from "../src/schema.ts";

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    await cleanupQueue.pop()!();
  }
});

function buildMinimalGguf(metadata: Array<{ key: string; value: string | number }>): Uint8Array {
  const chunks: Uint8Array[] = [];
  const pushU32 = (n: number) => {
    const b = new ArrayBuffer(4);
    new DataView(b).setUint32(0, n, true);
    chunks.push(new Uint8Array(b));
  };
  const pushU64 = (n: number) => {
    const b = new ArrayBuffer(8);
    new DataView(b).setBigUint64(0, BigInt(n), true);
    chunks.push(new Uint8Array(b));
  };
  const pushStr = (s: string) => {
    const enc = new TextEncoder().encode(s);
    pushU64(enc.length);
    chunks.push(enc);
  };

  chunks.push(new TextEncoder().encode("GGUF"));
  pushU32(3);
  pushU64(0);
  pushU64(metadata.length);

  for (const entry of metadata) {
    pushStr(entry.key);
    if (typeof entry.value === "string") {
      pushU32(8); // STRING
      pushStr(entry.value);
    } else {
      pushU32(4); // UINT32
      pushU32(entry.value);
    }
  }

  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

describe("probe and template hints", () => {
  test("extractTemplateThinkingHints parses Qwen4 efforts and enable_thinking", () => {
    const hints = extractTemplateThinkingHints(`
      {%- if enable_thinking is not none -%}{%- endif -%}
      {%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}
    `);
    expect(hints).toEqual({
      hasChatTemplate: true,
      supportsReasoningEffort: true,
      supportsEnableThinking: true,
      detectedEfforts: ["xhigh", "high", "low", "off"],
    });
  });

  test("probeEnvironment and CLI probe --json report hardware, binaries, and model sizing", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-probe-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const modelsDir = path.join(tmpDir, "models");
    const exl3Dir = path.join(modelsDir, "Qwen4-EXL3");
    await fs.mkdir(exl3Dir, { recursive: true });
    await Bun.write(
      path.join(exl3Dir, "config.json"),
      JSON.stringify({
        architectures: ["Qwen4MoeForCausalLM"],
        max_position_embeddings: 262144,
        num_hidden_layers: 48,
        num_experts: 256,
        num_experts_per_tok: 8,
        quantization_config: { quant_method: "exl3", bits: 4.17 },
      }),
    );
    await Bun.write(
      path.join(exl3Dir, "chat_template.jinja"),
      "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}",
    );
    await Bun.write(path.join(exl3Dir, "model.safetensors"), new Uint8Array(2048));

    const ggufPath = path.join(modelsDir, "Tiny-Test.gguf");
    await Bun.write(
      ggufPath,
      buildMinimalGguf([
        { key: "general.name", value: "Tiny Test" },
        { key: "general.architecture", value: "qwen4moe" },
        { key: "qwen4moe.context_length", value: 131072 },
        { key: "qwen4moe.block_count", value: 40 },
        { key: "qwen4moe.expert_count", value: 128 },
        { key: "qwen4moe.expert_used_count", value: 8 },
        { key: "tokenizer.chat_template", value: "<think>{{ enable_thinking }}</think>" },
      ]),
    );

    const probeDeps: ProbeDeps = {
      configPath: path.join(tmpDir, "config.yaml"),
      t3SettingsPath: path.join(tmpDir, "settings.json"),
      systemdUnitPath: path.join(tmpDir, "t3-local.service"),
      syncPaths: {
        pi: path.join(tmpDir, "pi.json"),
        opencode: path.join(tmpDir, "opencode.json"),
        omp: path.join(tmpDir, "omp.yml"),
      },
      modelsDirOverride: modelsDir,
      executablePath: (candidate) =>
        candidate === "nvidia-smi" || candidate === "llama-server" || candidate === "pi"
          ? `/usr/bin/${candidate}`
          : undefined,
      runCommand: async (cmd) => {
        if (cmd[0]?.endsWith("nvidia-smi")) {
          return {
            ok: true,
            stdout: "0, NVIDIA GeForce RTX 5070 Ti, 12227, 11400, 620.85.02\n",
            stderr: "",
          };
        }
        if (cmd[1] === "--version") {
          return { ok: true, stdout: "version: b12966\n", stderr: "" };
        }
        return { ok: false, stdout: "", stderr: "" };
      },
      systemctl: async () => ({ ok: false, active: false, enabled: false, stdout: "", stderr: "" }),
      readProcMeminfo: async () => "MemTotal:       31457280 kB\nMemAvailable:   25165824 kB\n",
      cpuInfo: () => ({ model: "Intel Core Ultra 9", cores: 24, threads: 24 }),
    };

    const report = await probeEnvironment(probeDeps);
    expect(report.hardware.gpus).toHaveLength(1);
    expect(report.hardware.gpus[0]?.vramTotalMib).toBe(12227);
    expect(report.hardware.ram.totalBytes).toBe(31457280 * 1024);
    expect(report.inferenceServers.llamaServer.version).toBe("version: b12966");
    expect(report.harnesses.pi.installed).toBe(true);
    expect(report.harnesses.opencode.installed).toBe(false);
    expect(report.models).toHaveLength(2);

    const exl3 = report.models.find((m) => m.kind === "exl3")!;
    expect(exl3.totalBytes).toBe(2048);
    expect(exl3.layerCount).toBe(48);
    expect(exl3.expertCount).toBe(256);
    expect(exl3.bitsPerWeight).toBe(4.17);
    expect(exl3.templateThinkingHints.detectedEfforts).toEqual([
      "xhigh",
      "high",
      "low",
      "off",
    ]);

    const gguf = report.models.find((m) => m.kind === "gguf")!;
    expect(gguf.layerCount).toBe(40);
    expect(gguf.expertCount).toBe(128);
    expect(gguf.templateThinkingHints.supportsEnableThinking).toBe(true);

    const out: string[] = [];
    const code = await runCli(
      ["probe", "--models-dir", modelsDir, "--json"],
      { stdout: (line) => out.push(line), stderr: () => {} },
      { probeDeps },
    );
    expect(code).toBe(0);
    const parsed = JSON.parse(out.join("\n")) as typeof report;
    expect(parsed.models).toHaveLength(2);
  });
});

describe("validate, config schema, partial harnesses, stale systemd, and setup", () => {
  test("validateConfigFile reports warnings and errors and config schema emits JSON Schema", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-validate-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(
      configPath,
      `profiles:
  test-model:
    server: llama-server
    modelPath: ${path.join(tmpDir, "missing.gguf")}
    thinking:
      efforts: [low, high]
      defaultLevel: medium
`,
    );

    const validResult = await validateConfigFile(configPath);
    expect(validResult.valid).toBe(true);
    expect(validResult.warnings).toHaveLength(2);

    const out: string[] = [];
    const code = await runCli(
      ["validate", "--config", configPath, "--json"],
      { stdout: (line) => out.push(line), stderr: () => {} },
    );
    expect(code).toBe(0);
    expect(JSON.parse(out.join("\n")).valid).toBe(true);

    const schemaOut: string[] = [];
    const schemaCode = await runCli(
      ["config", "schema", "--json"],
      { stdout: (line) => schemaOut.push(line), stderr: () => {} },
    );
    expect(schemaCode).toBe(0);
    expect(JSON.parse(schemaOut.join("\n"))).toEqual(CONFIG_JSON_SCHEMA);
  });

  test("doctor passes with a single installed harness and repairs stale systemd ExecStart", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-partial-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(
      configPath,
      `profiles:
  alpha:
    server: llama-server
    modelPath: /models/alpha.gguf
`,
    );
    const settingsPath = path.join(tmpDir, "settings.json");
    await Bun.write(settingsPath, JSON.stringify({ providerInstances: {} }));
    const systemdUnitPath = path.join(tmpDir, "t3-local.service");
    await Bun.write(
      systemdUnitPath,
      `[Unit]
Description=Stale
[Service]
ExecStart=/nonexistent/old/bin/t3-local serve
`,
    );

    const systemctlCalls: string[][] = [];
    const doctorDeps: DoctorDeps = {
      configPath,
      t3SettingsPath: settingsPath,
      systemdUnitPath,
      executablePath: (candidate) =>
        candidate === "llama-server" || candidate === "pi"
          ? `/usr/bin/${candidate}`
          : undefined,
      systemctl: async (args) => {
        systemctlCalls.push(args);
        if (args[1] === "is-active") {
          return { ok: true, active: true, enabled: false, stdout: "active\n", stderr: "" };
        }
        if (args[1] === "is-enabled") {
          return { ok: true, active: false, enabled: true, stdout: "enabled\n", stderr: "" };
        }
        return { ok: true, active: false, enabled: false, stdout: "", stderr: "" };
      },
    };

    const before = await runDoctor(doctorDeps);
    expect(before.checks.find((c) => c.id === "harness")?.status).toBe("pass");
    expect(before.checks.find((c) => c.id === "systemd")?.status).toBe("fail");

    const fixed = await runDoctor(doctorDeps, { fix: true });
    expect(fixed.exitCode).toBe(0);
    expect(fixed.checks.find((c) => c.id === "systemd")?.status).toBe("pass");
    expect(systemctlCalls).toContainEqual(["--user", "restart", "t3-local.service"]);

    const updatedSettings = JSON.parse(await fs.readFile(settingsPath, "utf8")) as any;
    expect(updatedSettings.providerInstances.pi.enabled).toBe(true);
    expect(updatedSettings.providerInstances.opencode).toBeUndefined();
  });

  test("setup --dry-run --json and setup --json orchestrate scan, sync, and doctor --fix", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-setup-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const modelsDir = path.join(tmpDir, "models");
    await fs.mkdir(modelsDir, { recursive: true });
    await Bun.write(
      path.join(modelsDir, "Demo.gguf"),
      buildMinimalGguf([
        { key: "general.name", value: "Demo Model" },
        { key: "general.architecture", value: "llama" },
        { key: "llama.context_length", value: 32768 },
      ]),
    );

    const configPath = path.join(tmpDir, "config.yaml");
    const settingsPath = path.join(tmpDir, "settings.json");
    const systemdUnitPath = path.join(tmpDir, "t3-local.service");
    const syncPaths = {
      pi: path.join(tmpDir, "pi.json"),
      opencode: path.join(tmpDir, "opencode.json"),
      omp: path.join(tmpDir, "omp.yml"),
    };

    const doctorDeps: DoctorDeps = {
      configPath,
      t3SettingsPath: settingsPath,
      systemdUnitPath,
      executablePath: (candidate) =>
        candidate === "llama-server" || candidate === "pi"
          ? `/usr/bin/${candidate}`
          : undefined,
      systemctl: async (args) => {
        if (args[1] === "is-active") {
          return { ok: true, active: true, enabled: false, stdout: "active\n", stderr: "" };
        }
        if (args[1] === "is-enabled") {
          return { ok: true, active: false, enabled: true, stdout: "enabled\n", stderr: "" };
        }
        return { ok: true, active: false, enabled: false, stdout: "", stderr: "" };
      },
    };

    const dryOut: string[] = [];
    const dryCode = await runCli(
      ["setup", "--config", configPath, "--models-dir", modelsDir, "--dry-run", "--json"],
      { stdout: (line) => dryOut.push(line), stderr: () => {} },
      { syncPaths, doctorDeps },
    );
    expect(dryCode).toBe(1); // config and unit do not exist yet on dry-run
    const dryPayload = JSON.parse(dryOut.join("\n"));
    expect(dryPayload.dryRun).toBe(true);
    expect(dryPayload.scan.added).toHaveLength(1);
    expect(dryPayload.sync.map((r: any) => r.target)).toEqual(["pi"]);
    expect(await Bun.file(configPath).exists()).toBe(false);

    const setupOut: string[] = [];
    const setupCode = await runCli(
      ["setup", "--config", configPath, "--models-dir", modelsDir, "--json"],
      { stdout: (line) => setupOut.push(line), stderr: () => {} },
      { syncPaths, doctorDeps },
    );
    expect(setupCode).toBe(0);
    const setupPayload = JSON.parse(setupOut.join("\n"));
    expect(setupPayload.ok).toBe(true);
    expect(setupPayload.scan.wrote).toBe(true);
    expect(setupPayload.sync.map((r: any) => r.target)).toEqual(["pi"]);
    expect(await Bun.file(syncPaths.pi).exists()).toBe(true);
    expect(await Bun.file(syncPaths.opencode).exists()).toBe(false);
  });
});
