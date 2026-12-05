import { afterEach, describe, expect, test } from "bun:test";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { runCli } from "../src/cli.ts";
import {
  parseConfigYaml,
  type LaunchProfile,
  type T3LocalConfig,
} from "../src/config.ts";
import {
  resolveSyncPaths,
  syncHarnesses,
  type SyncPaths,
} from "../src/sync/index.ts";

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    const fn = cleanupQueue.pop()!;
    await fn();
  }
});

function makeProfile(
  id: string,
  overrides: Partial<LaunchProfile> = {},
): LaunchProfile {
  return {
    id,
    server: "llama-server",
    modelPath: `/models/${id}.gguf`,
    ...overrides,
  };
}

function makeConfig(profiles: LaunchProfile[]): T3LocalConfig {
  return {
    daemon: {
      host: "127.0.0.1",
      port: 11435,
      startupTimeoutMs: 120_000,
      idleTimeoutMs: 900_000,
      queueTimeoutMs: 30_000,
      stopGraceMs: 5_000,
    },
    servers: {
      llamaServer: {
        binaryPath: "llama-server",
        host: "127.0.0.1",
        port: 11436,
      },
    },
    profiles: Object.fromEntries(profiles.map((profile) => [profile.id, profile])),
  };
}

const ALPHA = makeProfile("alpha", {
  name: "Alpha Model",
  alias: "alpha-alias",
  contextWindow: 131072,
  maxTokens: 32768,
  reasoning: true,
  toolCall: true,
  input: ["text", "image"],
  thinking: {
    mode: "effort",
    efforts: ["low", "high"],
    defaultLevel: "low",
  },
  compat: {
    supportsDeveloperRole: false,
    supportsUsageInStreaming: true,
    supportsReasoningEffort: true,
    reasoningEffortMap: { low: "low", high: "high" },
    reasoningContentField: "reasoning_content",
  },
});

const BETA = makeProfile("beta", {
  contextWindow: 32768,
  maxTokens: 8192,
  reasoning: false,
  toolCall: false,
  input: ["text"],
});

interface TempHarnessPaths {
  dir: string;
  paths: SyncPaths;
}

async function makeTempHarnessPaths(): Promise<TempHarnessPaths> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-sync-"));
  cleanupQueue.push(() => fs.rm(dir, { recursive: true, force: true }));
  return {
    dir,
    paths: {
      pi: path.join(dir, "pi", "agent", "models.json"),
      opencode: path.join(dir, "config", "opencode", "opencode.json"),
      omp: path.join(dir, "omp", "agent", "models.yml"),
    },
  };
}

async function readJson(filePath: string): Promise<Record<string, any>> {
  return JSON.parse(await fs.readFile(filePath, "utf8")) as Record<string, any>;
}

async function writeJson(filePath: string, value: unknown): Promise<void> {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  await Bun.write(filePath, `${JSON.stringify(value, null, 2)}\n`);
}

async function assertNoTempFiles(directory: string): Promise<void> {
  const entries = await fs.readdir(directory);
  expect(entries.filter((entry) => entry.endsWith(".tmp"))).toEqual([]);
}

describe("config capability metadata", () => {
  test("parses unified capability and compatibility fields with defaults", () => {
    const config = parseConfigYaml(`
profiles:
  rich:
    server: llama-server
    modelPath: /models/rich.gguf
    name: Rich Model
    reasoning: true
    toolCall: true
    input: [text, image]
    api: openai-responses
    thinking:
      mode: effort
      efforts: [low, high]
      defaultLevel: low
    compat:
      supportsDeveloperRole: false
      supportsUsageInStreaming: true
      supportsReasoningEffort: true
      reasoningEffortMap:
        medium: high
      reasoningContentField: reasoning_content
  plain:
    server: llama-server
    modelPath: /models/plain.gguf
`);

    const rich = config.profiles.rich!;
    expect(rich.name).toBe("Rich Model");
    expect(rich.reasoning).toBe(true);
    expect(rich.toolCall).toBe(true);
    expect(rich.input).toEqual(["text", "image"]);
    expect(rich.api).toBe("openai-responses");
    expect(rich.thinking).toEqual({
      mode: "effort",
      efforts: ["low", "high"],
      defaultLevel: "low",
    });
    expect(rich.compat).toEqual({
      supportsDeveloperRole: false,
      supportsUsageInStreaming: true,
      supportsReasoningEffort: true,
      reasoningEffortMap: { medium: "high" },
      reasoningContentField: "reasoning_content",
    });

    expect(config.profiles.plain!.input).toEqual(["text"]);
    expect(config.profiles.plain!.api).toBe("openai-completions");
  });
});

describe("sync paths", () => {
  test("resolves Pi, OpenCode, and Oh My Pi paths from HOME and XDG", () => {
    expect(
      resolveSyncPaths({
        HOME: "/tmp/home",
        XDG_CONFIG_HOME: "/tmp/xdg",
      }),
    ).toEqual({
      pi: "/tmp/home/.pi/agent/models.json",
      opencode: "/tmp/xdg/opencode/opencode.json",
      omp: "/tmp/home/.omp/agent/models.yml",
    });

    expect(resolveSyncPaths({ HOME: "/tmp/home" })).toEqual({
      pi: "/tmp/home/.pi/agent/models.json",
      opencode: "/tmp/home/.config/opencode/opencode.json",
      omp: "/tmp/home/.omp/agent/models.yml",
    });
  });
});

describe("harness writers", () => {
  test("creates Pi models.json from scratch with full model metadata", async () => {
    const { paths } = await makeTempHarnessPaths();

    const results = await syncHarnesses({
      config: makeConfig([ALPHA]),
      paths,
      only: ["pi"],
    });

    expect(results).toHaveLength(1);
    expect(results[0]).toMatchObject({
      target: "pi",
      path: paths.pi,
      changed: true,
      dryRun: false,
    });

    const file = await readJson(paths.pi);
    expect(file.providers["t3-local"]).toEqual({
      baseUrl: "http://127.0.0.1:11435/v1",
      api: "openai-completions",
      apiKey: "t3-local",
      models: [
        {
          id: "alpha",
          name: "Alpha Model",
          reasoning: true,
          thinkingLevelMap: {
            off: null,
            minimal: null,
            low: "low",
            medium: null,
            high: "high",
          },
          input: ["text", "image"],
          contextWindow: 131072,
          maxTokens: 32768,
          compat: {
            supportsDeveloperRole: false,
            supportsUsageInStreaming: true,
            supportsReasoningEffort: true,
            reasoningContentField: "reasoning_content",
          },
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        },
      ],
    });
    await assertNoTempFiles(path.dirname(paths.pi));

    const second = await syncHarnesses({
      config: makeConfig([ALPHA]),
      paths,
      only: ["pi"],
    });
    expect(second[0]!.changed).toBe(false);
  });

  test("creates OpenCode opencode.json with provider, model limits, and tool support", async () => {
    const { paths } = await makeTempHarnessPaths();

    await syncHarnesses({
      config: makeConfig([ALPHA, BETA]),
      paths,
      only: ["opencode"],
    });

    const file = await readJson(paths.opencode);
    expect(file.$schema).toBe("https://opencode.ai/config.json");
    expect(file.provider["t3-local"]).toEqual({
      npm: "@ai-sdk/openai-compatible",
      name: "T3 Local",
      options: {
        baseURL: "http://127.0.0.1:11435/v1",
        apiKey: "t3-local",
      },
      models: {
        alpha: {
          name: "Alpha Model",
          limit: { context: 131072, output: 32768 },
          reasoning: true,
          tool_call: true,
          variants: {
            low: { reasoningEffort: "low" },
            high: { reasoningEffort: "high" },
          },
        },
        beta: {
          name: "beta",
          limit: { context: 32768, output: 8192 },
          reasoning: false,
          tool_call: false,
        },
      },
    });
    await assertNoTempFiles(path.dirname(paths.opencode));
  });

  test("creates Oh My Pi models.yml with thinking and tool capability translation", async () => {
    const { paths } = await makeTempHarnessPaths();

    await syncHarnesses({
      config: makeConfig([ALPHA]),
      paths,
      only: ["omp"],
    });

    const file = Bun.YAML.parse(await fs.readFile(paths.omp, "utf8")) as {
      providers: Record<string, any>;
    };
    expect(file.providers["t3-local"]).toEqual({
      baseUrl: "http://127.0.0.1:11435/v1",
      api: "openai-completions",
      apiKey: "t3-local",
      models: [
        {
          id: "alpha",
          name: "Alpha Model",
          reasoning: true,
          thinking: {
            mode: "effort",
            efforts: ["low", "high"],
            defaultLevel: "low",
          },
          supportsTools: true,
          input: ["text", "image"],
          contextWindow: 131072,
          maxTokens: 32768,
          compat: {
            supportsDeveloperRole: false,
            supportsUsageInStreaming: true,
            supportsReasoningEffort: true,
            reasoningEffortMap: { low: "low", high: "high" },
            reasoningContentField: "reasoning_content",
          },
          cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        },
      ],
    });
    await assertNoTempFiles(path.dirname(paths.omp));
  });

  test("preserves unrelated providers and settings while merging managed blocks", async () => {
    const { paths } = await makeTempHarnessPaths();
    const config = makeConfig([ALPHA]);

    await writeJson(paths.pi, {
      $schema: "https://pi.dev/schemas/models.schema.json",
      providers: {
        cloud: {
          baseUrl: "https://api.example.com/v1",
          apiKey: "$CLOUD_KEY",
          models: [{ id: "cloud-model" }],
        },
      },
      customSetting: { keep: true },
    });
    await writeJson(paths.opencode, {
      $schema: "https://opencode.ai/config.json",
      plugin: ["example-plugin@1.0.0"],
      mcp: { docs: { type: "remote", url: "https://example.com/mcp" } },
      provider: {
        cloud: {
          npm: "@ai-sdk/anthropic",
          options: { apiKey: "secret" },
          models: { "cloud-model": { name: "Cloud" } },
        },
      },
    });
    await fs.mkdir(path.dirname(paths.omp), { recursive: true });
    await Bun.write(
      paths.omp,
      `providers:
  cloud:
    baseUrl: https://api.example.com/v1
    apiKey: "$CLOUD_KEY"
    models:
      - id: cloud-model
unrelated: keep
`,
    );

    await syncHarnesses({
      config,
      paths,
      only: ["pi", "opencode", "omp"],
    });

    const pi = await readJson(paths.pi);
    expect(pi.$schema).toBe("https://pi.dev/schemas/models.schema.json");
    expect(pi.customSetting).toEqual({ keep: true });
    expect(pi.providers.cloud).toEqual({
      baseUrl: "https://api.example.com/v1",
      apiKey: "$CLOUD_KEY",
      models: [{ id: "cloud-model" }],
    });
    expect(pi.providers["t3-local"].models[0].id).toBe("alpha");

    const opencode = await readJson(paths.opencode);
    expect(opencode.plugin).toEqual(["example-plugin@1.0.0"]);
    expect(opencode.mcp.docs.url).toBe("https://example.com/mcp");
    expect(opencode.provider.cloud).toEqual({
      npm: "@ai-sdk/anthropic",
      options: { apiKey: "secret" },
      models: { "cloud-model": { name: "Cloud" } },
    });
    expect(opencode.provider["t3-local"].models.alpha).toBeDefined();

    const omp = Bun.YAML.parse(await fs.readFile(paths.omp, "utf8")) as {
      providers: Record<string, any>;
      unrelated: string;
    };
    expect(omp.unrelated).toBe("keep");
    expect(omp.providers.cloud).toEqual({
      baseUrl: "https://api.example.com/v1",
      apiKey: "$CLOUD_KEY",
      models: [{ id: "cloud-model" }],
    });
    expect(omp.providers["t3-local"].models[0].id).toBe("alpha");
  });

  test("prunes removed Launch Profiles from the managed provider only", async () => {
    const { paths } = await makeTempHarnessPaths();
    await writeJson(paths.pi, {
      providers: {
        cloud: { baseUrl: "https://example.com/v1", models: [{ id: "keep" }] },
      },
    });

    await syncHarnesses({
      config: makeConfig([ALPHA, BETA]),
      paths,
      only: ["pi"],
    });
    let file = await readJson(paths.pi);
    expect(file.providers["t3-local"].models.map((m: any) => m.id)).toEqual([
      "alpha",
      "beta",
    ]);

    await syncHarnesses({
      config: makeConfig([ALPHA]),
      paths,
      only: ["pi"],
    });
    file = await readJson(paths.pi);
    expect(file.providers["t3-local"].models.map((m: any) => m.id)).toEqual([
      "alpha",
    ]);
    expect(file.providers.cloud).toEqual({
      baseUrl: "https://example.com/v1",
      models: [{ id: "keep" }],
    });
  });

  test("dry-run returns would-be content without creating or modifying files", async () => {
    const { paths } = await makeTempHarnessPaths();
    const config = makeConfig([ALPHA]);

    const results = await syncHarnesses({
      config,
      paths,
      only: ["pi", "opencode"],
      dryRun: true,
    });

    expect(results.map((result) => result.target)).toEqual(["pi", "opencode"]);
    expect(results.every((result) => result.changed && result.dryRun)).toBe(true);
    expect(results[0]!.content).toContain('"t3-local"');
    await expect(fs.access(paths.pi)).rejects.toThrow();
    await expect(fs.access(paths.opencode)).rejects.toThrow();

    await writeJson(paths.opencode, {
      provider: { cloud: { models: { keep: { name: "Keep" } } } },
    });
    const existing = await fs.readFile(paths.opencode, "utf8");
    const dry = await syncHarnesses({
      config,
      paths,
      only: ["opencode"],
      dryRun: true,
    });
    expect(dry[0]!.changed).toBe(true);
    expect(await fs.readFile(paths.opencode, "utf8")).toBe(existing);
  });

  test("default targets include Oh My Pi only when its config already exists", async () => {
    const { paths } = await makeTempHarnessPaths();
    const config = makeConfig([ALPHA]);

    const withoutOmp = await syncHarnesses({ config, paths });
    expect(withoutOmp.map((result) => result.target)).toEqual([
      "pi",
      "opencode",
    ]);

    await fs.mkdir(path.dirname(paths.omp), { recursive: true });
    await Bun.write(paths.omp, "providers: {}\n");

    const withOmp = await syncHarnesses({ config, paths });
    expect(withOmp.map((result) => result.target)).toEqual([
      "pi",
      "opencode",
      "omp",
    ]);
  });
});

describe("sync CLI", () => {
  test("runCli syncs targets and supports dry-run with injected paths", async () => {
    const { dir, paths } = await makeTempHarnessPaths();
    const configPath = path.join(dir, "config.yaml");
    await Bun.write(
      configPath,
      `profiles:
  alpha:
    server: llama-server
    modelPath: /models/alpha.gguf
    name: Alpha Model
    contextWindow: 131072
    maxTokens: 32768
    reasoning: true
    toolCall: true
    input: [text, image]
    compat:
      supportsDeveloperRole: false
      reasoningContentField: reasoning_content
  beta:
    server: llama-server
    modelPath: /models/beta.gguf
    contextWindow: 32768
    maxTokens: 8192
`,
    );

    const dryRunLogs: string[] = [];
    const dryRunCode = await runCli(
      ["sync", "--config", configPath, "--only", "pi,opencode", "--dry-run"],
      {
        stdout: (line) => dryRunLogs.push(line),
        stderr: (line) => dryRunLogs.push(line),
      },
      { syncPaths: paths },
    );

    expect(dryRunCode).toBe(0);
    expect(dryRunLogs).toContain(`Would update pi: ${paths.pi}`);
    expect(dryRunLogs).toContain(`Would update opencode: ${paths.opencode}`);
    await expect(fs.access(paths.pi)).rejects.toThrow();
    await expect(fs.access(paths.opencode)).rejects.toThrow();

    const logs: string[] = [];
    const code = await runCli(
      ["sync", "--config", configPath, "--only", "pi,opencode"],
      {
        stdout: (line) => logs.push(line),
        stderr: (line) => logs.push(line),
      },
      { syncPaths: paths },
    );

    expect(code).toBe(0);
    expect(logs).toContain(`Updated pi: ${paths.pi}`);
    expect(logs).toContain(`Updated opencode: ${paths.opencode}`);

    const pi = await readJson(paths.pi);
    expect(pi.providers["t3-local"].models.map((m: any) => m.id)).toEqual([
      "alpha",
      "beta",
    ]);
    const opencode = await readJson(paths.opencode);
    expect(opencode.provider["t3-local"].models.alpha.tool_call).toBe(true);
    expect(opencode.provider["t3-local"].models.beta.tool_call).toBe(true);
  });

  test("runCli rejects unknown sync targets without writing", async () => {
    const { dir, paths } = await makeTempHarnessPaths();
    const configPath = path.join(dir, "config.yaml");
    await Bun.write(
      configPath,
      `profiles:
  alpha:
    server: llama-server
    modelPath: /models/alpha.gguf
`,
    );

    const logs: string[] = [];
    const code = await runCli(
      ["sync", "--config", configPath, "--only", "pi,unknown"],
      {
        stdout: (line) => logs.push(line),
        stderr: (line) => logs.push(line),
      },
      { syncPaths: paths },
    );

    expect(code).toBe(1);
    expect(logs.join("\n")).toContain("Unknown sync target 'unknown'");
    await expect(fs.access(paths.pi)).rejects.toThrow();
  });
});
