import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, test } from "bun:test";
import type { Server } from "bun";
import type {
  LaunchSpec,
  ServerProcess,
  ServerSpawner,
} from "../src/adapters/inference-server.ts";
import { getInferenceServerAdapter } from "../src/adapters/inference-server.ts";
import { tabbyApiAdapter } from "../src/adapters/tabby-api.ts";
import {
  ConfigError,
  parseConfigYaml,
  TABBY_API_DEFAULTS,
  type T3LocalConfig,
} from "../src/config.ts";
import { startProxyDaemon, type ProxyDaemon } from "../src/daemon/proxy.ts";

interface StubServerBehavior {
  /** Number of failing `/v1/model` responses before readiness. */
  loadingResponsesBeforeReady?: number;
  /** Fail with 404 (model not yet exposed) before 503s (loading). */
  startWithNotFound?: boolean;
  exitImmediatelyWithCode?: number;
}

interface StubHarness {
  spawner: ServerSpawner;
  launchedSpecs: LaunchSpec[];
  modelCalls: number;
  readyCalls: number;
  killCount: number;
  stopAll(): Promise<void>;
}

function createStubTabbyHarness(
  behavior: StubServerBehavior = {},
): StubHarness {
  const activeServers = new Set<Server<undefined>>();
  const launchedSpecs: LaunchSpec[] = [];
  let modelCalls = 0;
  let readyCalls = 0;
  let killCount = 0;

  const spawner: ServerSpawner = (spec) => {
    launchedSpecs.push(spec);
    const targetUrl = new URL(spec.baseUrl);
    const port = Number(targetUrl.port);
    let resolveExited!: (code: number) => void;
    const exited = new Promise<number>((resolve) => {
      resolveExited = resolve;
    });

    if (behavior.exitImmediatelyWithCode !== undefined) {
      const exitCode = behavior.exitImmediatelyWithCode;
      queueMicrotask(() => resolveExited(exitCode));
      return {
        pid: 90000,
        exited,
        kill() {
          killCount += 1;
        },
      };
    }

    const neededFailures = behavior.loadingResponsesBeforeReady ?? 0;

    const stubServer = Bun.serve({
      hostname: targetUrl.hostname,
      port,
      async fetch(req) {
        const reqUrl = new URL(req.url);

        // TabbyAPI's readiness endpoint: 404/503 until the model container loads.
        if (req.method === "GET" && reqUrl.pathname === "/v1/model") {
          modelCalls += 1;
          if (behavior.startWithNotFound && modelCalls === 1) {
            return Response.json(
              { detail: "No model loaded" },
              { status: 404 },
            );
          }
          const failureOffset = behavior.startWithNotFound ? 1 : 0;
          if (modelCalls - failureOffset <= neededFailures) {
            return Response.json(
              { detail: "Model is loading" },
              { status: 503 },
            );
          }
          readyCalls += 1;
          return Response.json({
            model_name: "Qwen3-EXL3",
            status: "loaded",
          });
        }

        if (req.method === "POST" && reqUrl.pathname === "/v1/chat/completions") {
          const body = (await req.json()) as {
            model: string;
            stream?: boolean;
            messages?: Array<{ content: string }>;
          };

          if (body.stream) {
            const encoder = new TextEncoder();
            const stream = new ReadableStream({
              async start(controller) {
                const chunks = [
                  `data: ${JSON.stringify({ id: "chatcmpl-tabby", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { content: "EXL3 " } }] })}\n\n`,
                  `data: ${JSON.stringify({ id: "chatcmpl-tabby", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { content: "stream" } }] })}\n\n`,
                  "data: [DONE]\n\n",
                ];
                for (const chunk of chunks) {
                  controller.enqueue(encoder.encode(chunk));
                  await Bun.sleep(5);
                }
                controller.close();
              },
            });

            return new Response(stream, {
              headers: {
                "content-type": "text/event-stream; charset=utf-8",
                "cache-control": "no-cache",
              },
            });
          }

          return Response.json({
            id: "chatcmpl-tabby",
            object: "chat.completion",
            model: body.model,
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content: `Tabby echo: ${body.messages?.[0]?.content ?? ""}`,
                },
                finish_reason: "stop",
              },
            ],
          });
        }

        return new Response("Not found", { status: 404 });
      },
    });

    activeServers.add(stubServer);

    const proc: ServerProcess = {
      pid: 52000 + launchedSpecs.length,
      exited,
      kill() {
        killCount += 1;
        stubServer.stop(true);
        activeServers.delete(stubServer);
        resolveExited(0);
      },
    };
    return proc;
  };

  return {
    spawner,
    launchedSpecs,
    get modelCalls() {
      return modelCalls;
    },
    get readyCalls() {
      return readyCalls;
    },
    get killCount() {
      return killCount;
    },
    async stopAll() {
      for (const srv of activeServers) {
        srv.stop(true);
      }
      activeServers.clear();
    },
  };
}

async function findFreePort(): Promise<number> {
  const srv = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch() {
      return new Response("ok");
    },
  });
  const port = srv.port!;
  srv.stop(true);
  return port;
}

function makeTabbyProfile(port: number) {
  return {
    id: "qwen3-exl3",
    server: "tabby-api" as const,
    modelName: "Qwen3-32B-exl3-4.0bpw",
    modelDir: "/profile-models",
    backend: "exllamav3",
    maxSeqLen: 32_768,
    cacheSize: 32_768,
    cacheMode: "Q8",
    maxBatchSize: 2,
    gpuSplitAuto: false,
    autosplitReserve: [96, 512],
    cpuMoeSplitExperts: 12,
    cpuMoeThreads: 8,
    cpuMoePinnedArena: true,
    ngramRam: true,
    chunkSize: 1_024,
    outputChunking: true,
    warmup: true,
    reasoning: true,
    toolFormat: "qwen3_coder",
    disableAuth: true,
    extraArgs: ["--unsafe-launch"],
  };
}

function makeTestConfig(tabbyPort: number, startupTimeoutMs = 5_000): T3LocalConfig {
  return {
    daemon: {
      host: "127.0.0.1",
      port: 0,
      startupTimeoutMs,
      idleTimeoutMs: 0,
      queueTimeoutMs: 5_000,
      stopGraceMs: 1_000,
    },
    servers: {
      llamaServer: {
        binaryPath: "llama-server",
        host: "127.0.0.1",
        port: 11436,
      },
      tabbyApi: {
        pythonPath: "/home/seand/.local/opt/exllamav3-venv/bin/python",
        entryScript: "main.py",
        workingDir: "/home/seand/.local/opt/tabbyAPI",
        host: "127.0.0.1",
        port: tabbyPort,
        modelDir: "/models",
      },
    },
    profiles: {
      "qwen3-exl3": makeTabbyProfile(tabbyPort),
    },
  };
}

function flagValue(command: string[], flag: string): string | undefined {
  const index = command.indexOf(flag);
  return index >= 0 ? command[index + 1] : undefined;
}

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    const fn = cleanupQueue.pop()!;
    await fn();
  }
});

describe("tabby-api config schema", () => {
  test("applies servers.tabbyApi defaults when omitted", () => {
    const cfg = parseConfigYaml(`
profiles:
  exl3:
    server: tabby-api
    modelName: Qwen3-32B-exl3-4.0bpw
`);

    expect(cfg.servers.tabbyApi?.pythonPath).toBe(TABBY_API_DEFAULTS.pythonPath);
    expect(cfg.servers.tabbyApi?.entryScript).toBe("main.py");
    expect(cfg.servers.tabbyApi?.workingDir).toBe(
      path.join(os.homedir(), ".local/opt/tabbyAPI"),
    );
    expect(cfg.servers.tabbyApi?.host).toBe("127.0.0.1");
    expect(cfg.servers.tabbyApi?.port).toBe(11_437);
    expect(cfg.servers.tabbyApi?.modelDir).toBeUndefined();
    expect(cfg.profiles.exl3?.modelName).toBe("Qwen3-32B-exl3-4.0bpw");
    expect(cfg.profiles.exl3?.modelPath).toBeUndefined();
  });

  test("parses custom servers.tabbyApi paths and every EXL3 Launch Profile field", () => {
    const cfg = parseConfigYaml(`
servers:
  tabbyApi:
    pythonPath: /venvs/exl3/bin/python
    entryScript: server.py
    workingDir: /srv/tabbyAPI
    host: 127.0.0.2
    port: 12345
    modelDir: /srv/models
profiles:
  exl3:
    server: tabby-api
    modelName: Qwen3-32B-exl3-4.0bpw
    modelDir: /profile-models
    backend: exllamav3
    maxSeqLen: 32768
    cacheSize: 16384
    cacheMode: Q8
    maxBatchSize: 4
    gpuSplitAuto: false
    autosplitReserve: [96, 512]
    cpuMoeSplitExperts: 12
    cpuMoeThreads: 8
    cpuMoePinnedArena: true
    ngramRam: true
    chunkSize: 1024
    outputChunking: false
    warmup: true
    reasoning: false
    toolFormat: qwen3_coder
    disableAuth: true
    extraArgs: ["--unsafe-launch", "--log-requests", "true"]
`);

    expect(cfg.servers.tabbyApi).toEqual({
      pythonPath: "/venvs/exl3/bin/python",
      entryScript: "server.py",
      workingDir: "/srv/tabbyAPI",
      host: "127.0.0.2",
      port: 12_345,
      modelDir: "/srv/models",
    });

    const profile = cfg.profiles.exl3!;
    expect(profile.server).toBe("tabby-api");
    expect(profile.modelName).toBe("Qwen3-32B-exl3-4.0bpw");
    expect(profile.modelDir).toBe("/profile-models");
    expect(profile.backend).toBe("exllamav3");
    expect(profile.maxSeqLen).toBe(32_768);
    expect(profile.cacheSize).toBe(16_384);
    expect(profile.cacheMode).toBe("Q8");
    expect(profile.maxBatchSize).toBe(4);
    expect(profile.gpuSplitAuto).toBe(false);
    expect(profile.autosplitReserve).toEqual([96, 512]);
    expect(profile.cpuMoeSplitExperts).toBe(12);
    expect(profile.cpuMoeThreads).toBe(8);
    expect(profile.cpuMoePinnedArena).toBe(true);
    expect(profile.ngramRam).toBe(true);
    expect(profile.chunkSize).toBe(1_024);
    expect(profile.outputChunking).toBe(false);
    expect(profile.warmup).toBe(true);
    expect(profile.reasoning).toBe(false);
    expect(profile.toolFormat).toBe("qwen3_coder");
    expect(profile.disableAuth).toBe(true);
    expect(profile.extraArgs).toEqual([
      "--unsafe-launch",
      "--log-requests",
      "true",
    ]);
  });

  test("requires modelPath for llama-server and modelName or modelPath for tabby-api", () => {
    expect(() =>
      parseConfigYaml(`
profiles:
  broken:
    server: llama-server
`),
    ).toThrow(ConfigError);

    expect(() =>
      parseConfigYaml(`
profiles:
  broken:
    server: tabby-api
`),
    ).toThrow(ConfigError);

    // tabby-api accepts modelPath alone.
    const pathOnly = parseConfigYaml(`
profiles:
  exl3:
    server: tabby-api
    modelPath: /models/Qwen3-32B-exl3-4.0bpw
`);
    expect(pathOnly.profiles.exl3?.modelPath).toBe(
      "/models/Qwen3-32B-exl3-4.0bpw",
    );

    // tabby-api accepts both fields together.
    const both = parseConfigYaml(`
profiles:
  exl3:
    server: tabby-api
    modelName: Qwen3-32B-exl3-4.0bpw
    modelPath: /models/Qwen3-32B-exl3-4.0bpw
`);
    expect(both.profiles.exl3?.modelName).toBe("Qwen3-32B-exl3-4.0bpw");
    expect(both.profiles.exl3?.modelPath).toBe(
      "/models/Qwen3-32B-exl3-4.0bpw",
    );

    // Unsupported server kinds still fail.
    expect(() =>
      parseConfigYaml(`
profiles:
  other:
    server: ollama
    modelPath: /models/x.gguf
`),
    ).toThrow(ConfigError);
  });

  test("rejects malformed tabby-api option types", () => {
    expect(() =>
      parseConfigYaml(`
profiles:
  exl3:
    server: tabby-api
    modelName: Qwen3
    gpuSplitAuto: "yes"
`),
    ).toThrow(ConfigError);

    expect(() =>
      parseConfigYaml(`
profiles:
  exl3:
    server: tabby-api
    modelName: Qwen3
    autosplitReserve: [96, "512"]
`),
    ).toThrow(ConfigError);
  });
});

describe("tabby-api LaunchSpec", () => {
  test("is registered behind the Inference Server adapter contract", () => {
    expect(getInferenceServerAdapter("tabby-api")).toBe(tabbyApiAdapter);
  });

  test("builds the virtualenv command, cwd, kebab-case flags, and /v1/model health URL", () => {
    const config = makeTestConfig(23_456);
    const spec = tabbyApiAdapter.buildLaunchSpec(
      config.profiles["qwen3-exl3"]!,
      config,
    );

    expect(spec.command.slice(0, 6)).toEqual([
      "/home/seand/.local/opt/exllamav3-venv/bin/python",
      "main.py",
      "--host",
      "127.0.0.1",
      "--port",
      "23456",
    ]);
    expect(spec.cwd).toBe("/home/seand/.local/opt/tabbyAPI");
    expect(spec.baseUrl).toBe("http://127.0.0.1:23456");
    expect(spec.healthUrl).toBe("http://127.0.0.1:23456/v1/model");

    expect(flagValue(spec.command, "--model-name")).toBe(
      "Qwen3-32B-exl3-4.0bpw",
    );
    expect(flagValue(spec.command, "--model-dir")).toBe("/profile-models");
    expect(flagValue(spec.command, "--backend")).toBe("exllamav3");
    expect(flagValue(spec.command, "--max-seq-len")).toBe("32768");
    expect(flagValue(spec.command, "--cache-size")).toBe("32768");
    expect(flagValue(spec.command, "--cache-mode")).toBe("Q8");
    expect(flagValue(spec.command, "--max-batch-size")).toBe("2");
    expect(flagValue(spec.command, "--gpu-split-auto")).toBe("false");

    const reserveIndex = spec.command.indexOf("--autosplit-reserve");
    expect(reserveIndex).toBeGreaterThan(0);
    expect(spec.command.slice(reserveIndex, reserveIndex + 3)).toEqual([
      "--autosplit-reserve",
      "96",
      "512",
    ]);

    expect(flagValue(spec.command, "--cpu-moe-split-experts")).toBe("12");
    expect(flagValue(spec.command, "--cpu-moe-threads")).toBe("8");
    expect(flagValue(spec.command, "--cpu-moe-pinned-arena")).toBe("true");
    expect(flagValue(spec.command, "--ngram-ram")).toBe("true");
    expect(flagValue(spec.command, "--chunk-size")).toBe("1024");
    expect(flagValue(spec.command, "--output-chunking")).toBe("true");
    expect(flagValue(spec.command, "--warmup")).toBe("true");
    expect(flagValue(spec.command, "--reasoning")).toBe("true");
    expect(flagValue(spec.command, "--tool-format")).toBe("qwen3_coder");
    expect(flagValue(spec.command, "--disable-auth")).toBe("true");
    expect(spec.command.slice(-1)).toEqual(["--unsafe-launch"]);
  });

  test("falls back to modelPath, server modelDir, and TABBY_API_DEFAULTS", () => {
    const config: T3LocalConfig = {
      daemon: {
        host: "127.0.0.1",
        port: 0,
        startupTimeoutMs: 1_000,
        idleTimeoutMs: 0,
        queueTimeoutMs: 5_000,
        stopGraceMs: 1_000,
      },
      servers: {
        llamaServer: {
          binaryPath: "llama-server",
          host: "127.0.0.1",
          port: 11_436,
        },
        tabbyApi: {
          pythonPath: "/venv/python",
          entryScript: "main.py",
          workingDir: "/opt/tabby",
          host: "127.0.0.1",
          port: 22_222,
          modelDir: "/srv/models",
        },
      },
      profiles: {
        exl3: {
          id: "exl3",
          server: "tabby-api",
          modelPath: "/models/Qwen3-32B-exl3-4.0bpw",
        },
      },
    };

    const spec = tabbyApiAdapter.buildLaunchSpec(config.profiles.exl3!, config);
    expect(flagValue(spec.command, "--model-name")).toBe(
      "/models/Qwen3-32B-exl3-4.0bpw",
    );
    expect(flagValue(spec.command, "--model-dir")).toBe("/srv/models");
    expect(spec.cwd).toBe("/opt/tabby");

    const defaultsOnly: T3LocalConfig = {
      daemon: {
        host: "127.0.0.1",
        port: 0,
        startupTimeoutMs: 1_000,
        idleTimeoutMs: 0,
        queueTimeoutMs: 5_000,
        stopGraceMs: 1_000,
      },
      servers: {
        llamaServer: {
          binaryPath: "llama-server",
          host: "127.0.0.1",
          port: 11_436,
        },
      },
      profiles: {
        exl3: {
          id: "exl3",
          server: "tabby-api",
          modelName: "Qwen3",
        },
      },
    };

    const defaultSpec = tabbyApiAdapter.buildLaunchSpec(
      defaultsOnly.profiles.exl3!,
      defaultsOnly,
    );
    expect(defaultSpec.command[0]).toBe(TABBY_API_DEFAULTS.pythonPath);
    expect(defaultSpec.cwd).toBe(TABBY_API_DEFAULTS.workingDir);
    expect(defaultSpec.baseUrl).toBe("http://127.0.0.1:11437");
    expect(defaultSpec.healthUrl).toBe("http://127.0.0.1:11437/v1/model");
  });

  test("treats only 2xx /v1/model responses as ready", async () => {
    await expect(
      tabbyApiAdapter.isReady(new Response(null, { status: 200 })),
    ).resolves.toBe(true);
    await expect(
      tabbyApiAdapter.isReady(new Response(null, { status: 503 })),
    ).resolves.toBe(false);
    await expect(
      tabbyApiAdapter.isReady(new Response(null, { status: 404 })),
    ).resolves.toBe(false);
  });
});

describe("ProxyDaemon end-to-end with a tabby-api stub Inference Server", () => {
  test("cold-starts TabbyAPI, polls /v1/model through 503 loading, and reuses the warm server", async () => {
    const tabbyPort = await findFreePort();
    const harness = createStubTabbyHarness({
      loadingResponsesBeforeReady: 3,
    });
    const daemon = startProxyDaemon({
      config: makeTestConfig(tabbyPort),
      spawner: harness.spawner,
      pollIntervalMs: 10,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const firstRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen3-exl3",
        stream: false,
        messages: [{ role: "user", content: "ping" }],
      }),
    });

    expect(firstRes.status).toBe(200);
    const firstJson = (await firstRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(firstJson.choices[0]?.message.content).toBe("Tabby echo: ping");
    expect(harness.launchedSpecs).toHaveLength(1);

    const spec = harness.launchedSpecs[0]!;
    expect(spec.cwd).toBe("/home/seand/.local/opt/tabbyAPI");
    expect(spec.healthUrl).toBe(`http://127.0.0.1:${tabbyPort}/v1/model`);
    expect(spec.baseUrl).toBe(`http://127.0.0.1:${tabbyPort}`);
    expect(flagValue(spec.command, "--model-name")).toBe(
      "Qwen3-32B-exl3-4.0bpw",
    );
    expect(flagValue(spec.command, "--port")).toBe(String(tabbyPort));

    // Three 503s followed by the successful readiness response.
    expect(harness.modelCalls).toBeGreaterThanOrEqual(4);
    expect(harness.readyCalls).toBe(1);

    const secondRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen3-exl3",
        stream: false,
        messages: [{ role: "user", content: "again" }],
      }),
    });
    expect(secondRes.status).toBe(200);
    const secondJson = (await secondRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(secondJson.choices[0]?.message.content).toBe("Tabby echo: again");
    expect(harness.launchedSpecs).toHaveLength(1);
  });

  test("polls through an initial 404 before 503 loading and then reaches readiness", async () => {
    const tabbyPort = await findFreePort();
    const harness = createStubTabbyHarness({
      startWithNotFound: true,
      loadingResponsesBeforeReady: 2,
    });
    const daemon = startProxyDaemon({
      config: makeTestConfig(tabbyPort),
      spawner: harness.spawner,
      pollIntervalMs: 10,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const res = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen3-exl3",
        messages: [{ role: "user", content: "retry" }],
      }),
    });

    expect(res.status).toBe(200);
    expect(harness.launchedSpecs).toHaveLength(1);
    // 404 + two 503s + the 200.
    expect(harness.modelCalls).toBeGreaterThanOrEqual(4);
  });

  test("deduplicates concurrent cold starts and streams SSE chunks for tabby-api", async () => {
    const tabbyPort = await findFreePort();
    const harness = createStubTabbyHarness({
      loadingResponsesBeforeReady: 2,
    });
    const daemon = startProxyDaemon({
      config: makeTestConfig(tabbyPort),
      spawner: harness.spawner,
      pollIntervalMs: 10,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const makeStreamRequest = () =>
      fetch(`${daemon.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          model: "qwen3-exl3",
          stream: true,
          messages: [{ role: "user", content: "stream" }],
        }),
      });

    const [resA, resB] = await Promise.all([
      makeStreamRequest(),
      makeStreamRequest(),
    ]);

    expect(resA.status).toBe(200);
    expect(resB.status).toBe(200);
    expect(resA.headers.get("content-type")).toContain("text/event-stream");
    expect(harness.launchedSpecs).toHaveLength(1);

    const [textA, textB] = await Promise.all([resA.text(), resB.text()]);
    expect(textA).toContain('"content":"EXL3 "');
    expect(textA).toContain('"content":"stream"');
    expect(textA).toContain("data: [DONE]");
    expect(textB).toContain('"content":"EXL3 "');
    expect(textB).toContain("data: [DONE]");
  });

  test("returns a 502 when the TabbyAPI process exits during cold start", async () => {
    const tabbyPort = await findFreePort();
    let attempt = 0;
    const crashingSpawner: ServerSpawner = (spec) => {
      attempt += 1;
      if (attempt === 1) {
        return createStubTabbyHarness({
          exitImmediatelyWithCode: 1,
        }).spawner(spec);
      }
      const healthy = createStubTabbyHarness();
      cleanupQueue.push(() => healthy.stopAll());
      return healthy.spawner(spec);
    };

    const daemon = startProxyDaemon({
      config: makeTestConfig(tabbyPort),
      spawner: crashingSpawner,
      pollIntervalMs: 10,
    });
    cleanupQueue.push(() => daemon.stop());

    const failedRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen3-exl3",
        messages: [{ role: "user", content: "first" }],
      }),
    });
    expect(failedRes.status).toBe(502);

    const retryRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen3-exl3",
        messages: [{ role: "user", content: "retry" }],
      }),
    });
    expect(retryRes.status).toBe(200);
    const body = (await retryRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(body.choices[0]?.message.content).toBe("Tabby echo: retry");
  });
});
