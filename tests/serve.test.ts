import { afterEach, describe, expect, test } from "bun:test";
import type { Server } from "bun";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { LaunchSpec, ServerProcess, ServerSpawner } from "../src/adapters/inference-server.ts";
import { runCli } from "../src/cli.ts";
import {
  ConfigError,
  loadConfig,
  parseConfigYaml,
  resolveConfigPath,
  type T3LocalConfig,
} from "../src/config.ts";
import { startProxyDaemon, type ProxyDaemon } from "../src/daemon/proxy.ts";

interface StubServerBehavior {
  healthResponsesBeforeReady?: number;
  exitImmediatelyWithCode?: number;
}

interface StubHarness {
  spawner: ServerSpawner;
  launchedSpecs: LaunchSpec[];
  killCount: number;
  stopAll(): Promise<void>;
}

function createStubServerHarness(
  behavior: StubServerBehavior = {},
): StubHarness {
  const activeServers = new Set<Server<undefined>>();
  const launchedSpecs: LaunchSpec[] = [];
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
        pid: 99999,
        exited,
        kill() {
          killCount += 1;
        },
      };
    }

    let healthCalls = 0;
    const neededFailures = behavior.healthResponsesBeforeReady ?? 0;

    const stubServer = Bun.serve({
      hostname: targetUrl.hostname,
      port,
      async fetch(req) {
        const reqUrl = new URL(req.url);
        if (req.method === "GET" && reqUrl.pathname === "/health") {
          healthCalls += 1;
          if (healthCalls <= neededFailures) {
            return Response.json(
              { error: { code: 503, message: "Loading model" } },
              { status: 503 },
            );
          }
          return Response.json({ status: "ok" });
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
                  `data: ${JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { content: "Hello " } }] })}\n\n`,
                  `data: ${JSON.stringify({ id: "chatcmpl-1", object: "chat.completion.chunk", model: body.model, choices: [{ index: 0, delta: { content: "world" } }] })}\n\n`,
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
            id: "chatcmpl-1",
            object: "chat.completion",
            model: body.model,
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content: `Echo: ${body.messages?.[0]?.content ?? ""}`,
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
      pid: 42000 + launchedSpecs.length,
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

function makeTestConfig(llamaPort: number, startupTimeoutMs = 5_000): T3LocalConfig {
  return {
    daemon: {
      host: "127.0.0.1",
      port: 0,
      startupTimeoutMs,
      idleTimeoutMs: 900_000,
      queueTimeoutMs: 30_000,
      stopGraceMs: 5_000,
    },
    servers: {
      llamaServer: {
        binaryPath: "/home/seand/.local/bin/llama-server",
        host: "127.0.0.1",
        port: llamaPort,
      },
    },
    profiles: {
      "qwen4-gguf": {
        id: "qwen4-gguf",
        server: "llama-server",
        modelPath: "/models/Qwen4-35B-A3B-UD-IQ4_XS.gguf",
        alias: "Qwen4-35B-A3B-UD-IQ4_XS",
        contextWindow: 131072,
        gpuLayers: 999,
        flashAttn: "on",
        parallel: 1,
        threads: 12,
        cpuMoe: true,
        moeCacheMib: 5200,
        moeCacheCpuShare: 0,
        loadMode: "mmap",
        lazyMode: "on",
        overrideTensors: ["per_layer_token_embd=CPU"],
        cacheRam: 4096,
        jinja: true,
        reasoningFormat: "deepseek",
        temperature: 1.0,
        topP: 0.95,
        topK: 20,
        minP: 0.0,
      },
    },
  };
}

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    const fn = cleanupQueue.pop()!;
    await fn();
  }
});

describe("config loading and validation", () => {
  test("resolveConfigPath prefers T3_LOCAL_CONFIG then XDG_CONFIG_HOME", () => {
    expect(
      resolveConfigPath({
        T3_LOCAL_CONFIG: "/tmp/custom.yaml",
        XDG_CONFIG_HOME: "/tmp/xdg",
        HOME: "/tmp/home",
      }),
    ).toBe("/tmp/custom.yaml");

    expect(
      resolveConfigPath({
        XDG_CONFIG_HOME: "/tmp/xdg",
        HOME: "/tmp/home",
      }),
    ).toBe("/tmp/xdg/t3-local/config.yaml");

    expect(resolveConfigPath({ HOME: "/tmp/home" })).toBe(
      "/tmp/home/.config/t3-local/config.yaml",
    );
  });

  test("loads valid YAML config from disk with defaults", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-cfg-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const cfgPath = path.join(tmpDir, "config.yaml");
    await Bun.write(
      cfgPath,
      `
profiles:
  qwen4-gguf:
    server: llama-server
    modelPath: /models/qwen4.gguf
    contextWindow: 65536
    cpuMoe: true
`,
    );

    const cfg = await loadConfig(cfgPath);
    expect(cfg.daemon.host).toBe("127.0.0.1");
    expect(cfg.daemon.port).toBe(11435);
    expect(cfg.servers.llamaServer.binaryPath).toBe("llama-server");
    expect(cfg.profiles["qwen4-gguf"]?.modelPath).toBe("/models/qwen4.gguf");
    expect(cfg.profiles["qwen4-gguf"]?.contextWindow).toBe(65536);
    expect(cfg.profiles["qwen4-gguf"]?.cpuMoe).toBe(true);
  });

  test("rejects missing profiles, missing modelPath, and unsupported server kind", () => {
    expect(() => parseConfigYaml("profiles: {}")).toThrow(ConfigError);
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
  other:
    server: ollama
    modelPath: /models/x.gguf
`),
    ).toThrow(ConfigError);
  });

  test("parses examples/config.example.yaml and expands leading ~/", async () => {
    const examplePath = path.resolve(import.meta.dir, "../examples/config.example.yaml");
    const cfg = await loadConfig(examplePath);
    expect(cfg.modelsDir).toBe(path.join(os.homedir(), ".local/share/models"));
    expect(cfg.profiles["qwen4-gguf"]?.server).toBe("llama-server");
    expect(cfg.profiles["qwen4-gguf"]?.modelPath).toStartWith(os.homedir());
    expect(cfg.profiles["qwen4-exl3"]?.server).toBe("tabby-api");
    expect(cfg.servers.tabbyApi?.pythonPath).toStartWith(os.homedir());
  });
});

describe("ProxyDaemon end-to-end with stub Inference Server seam", () => {
  test("lists configured models on GET /v1/models without spawning an Inference Server", async () => {
    const llamaPort = await findFreePort();
    const harness = createStubServerHarness();
    const daemon = startProxyDaemon({
      config: makeTestConfig(llamaPort),
      spawner: harness.spawner,
      pollIntervalMs: 10,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const res = await fetch(`${daemon.url}/v1/models`);
    expect(res.status).toBe(200);
    const body = (await res.json()) as {
      object: string;
      data: Array<{ id: string; owned_by: string }>;
    };
    expect(body.object).toBe("list");
    expect(body.data.map((item) => item.id)).toEqual(["qwen4-gguf"]);
    expect(harness.launchedSpecs).toHaveLength(0);
  });

  test("rejects unknown Model IDs with OpenAI error JSON and zero spawns", async () => {
    const llamaPort = await findFreePort();
    const harness = createStubServerHarness();
    const daemon = startProxyDaemon({
      config: makeTestConfig(llamaPort),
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
        model: "missing-model",
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    expect(res.status).toBe(404);
    const err = (await res.json()) as { error: { code: string; param: string } };
    expect(err.error.code).toBe("model_not_found");
    expect(err.error.param).toBe("model");
    expect(harness.launchedSpecs).toHaveLength(0);
  });

  test("cold-starts llama-server on first request, waits through 503 loading, and reuses active server", async () => {
    const llamaPort = await findFreePort();
    const harness = createStubServerHarness({ healthResponsesBeforeReady: 2 });
    const daemon = startProxyDaemon({
      config: makeTestConfig(llamaPort),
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
        model: "qwen4-gguf",
        stream: false,
        messages: [{ role: "user", content: "ping" }],
      }),
    });

    expect(firstRes.status).toBe(200);
    const firstJson = (await firstRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(firstJson.choices[0]?.message.content).toBe("Echo: ping");
    expect(harness.launchedSpecs).toHaveLength(1);

    const cmd = harness.launchedSpecs[0]!.command;
    expect(cmd).toContain("/home/seand/.local/bin/llama-server");
    expect(cmd).toContain("-m");
    expect(cmd).toContain("/models/Qwen4-35B-A3B-UD-IQ4_XS.gguf");
    expect(cmd).toContain("--alias");
    expect(cmd).toContain("Qwen4-35B-A3B-UD-IQ4_XS");
    expect(cmd).toContain("-cmoe");
    expect(cmd).toContain("--moe-cache-mib");
    expect(cmd).toContain("5200");
    expect(cmd).toContain("-ot");
    expect(cmd).toContain("per_layer_token_embd=CPU");
    expect(cmd).toContain("--reasoning-format");
    expect(cmd).toContain("deepseek");

    // Second request reuses the warm server without spawning another process.
    const secondRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen4-gguf",
        stream: false,
        messages: [{ role: "user", content: "again" }],
      }),
    });
    expect(secondRes.status).toBe(200);
    const secondJson = (await secondRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(secondJson.choices[0]?.message.content).toBe("Echo: again");
    expect(harness.launchedSpecs).toHaveLength(1);
  });

  test("deduplicates concurrent cold-start requests and streams SSE chunks", async () => {
    const llamaPort = await findFreePort();
    const harness = createStubServerHarness({ healthResponsesBeforeReady: 2 });
    const daemon = startProxyDaemon({
      config: makeTestConfig(llamaPort),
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
          model: "qwen4-gguf",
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
    expect(textA).toContain('"content":"Hello "');
    expect(textA).toContain('"content":"world"');
    expect(textA).toContain("data: [DONE]");
    expect(textB).toContain("data: [DONE]");
  });

  test("recovers cleanly when an Inference Server crashes during cold start", async () => {
    const llamaPort = await findFreePort();
    let attempt = 0;
    const crashingSpawner: ServerSpawner = (spec) => {
      attempt += 1;
      if (attempt === 1) {
        return createStubServerHarness({ exitImmediatelyWithCode: 1 }).spawner(
          spec,
        );
      }
      const healthy = createStubServerHarness();
      cleanupQueue.push(() => healthy.stopAll());
      return healthy.spawner(spec);
    };

    const daemon = startProxyDaemon({
      config: makeTestConfig(llamaPort),
      spawner: crashingSpawner,
      pollIntervalMs: 10,
    });
    cleanupQueue.push(() => daemon.stop());

    const failedRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen4-gguf",
        messages: [{ role: "user", content: "first" }],
      }),
    });
    expect(failedRes.status).toBe(502);

    const retryRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen4-gguf",
        messages: [{ role: "user", content: "retry" }],
      }),
    });
    expect(retryRes.status).toBe(200);
    const body = (await retryRes.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(body.choices[0]?.message.content).toBe("Echo: retry");
  });

  test("runCli serve binds from config file and stops cleanly", async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-cli-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const cfgPath = path.join(tmpDir, "config.yaml");
    await Bun.write(
      cfgPath,
      `
daemon:
  host: 127.0.0.1
  port: 0
profiles:
  test-model:
    server: llama-server
    modelPath: /models/test.gguf
`,
    );

    const logs: string[] = [];
    const result = await runCli(["serve", "--config", cfgPath], {
      stdout: (line) => logs.push(line),
      stderr: (line) => logs.push(line),
    });

    expect(typeof result).not.toBe("number");
    const daemon = result as ProxyDaemon;
    cleanupQueue.push(() => daemon.stop());

    expect(logs[0]).toContain("t3-local Proxy Daemon listening on");
    const res = await fetch(`${daemon.url}/v1/models`);
    expect(res.status).toBe(200);
    const list = (await res.json()) as { data: Array<{ id: string }> };
    expect(list.data.map((m) => m.id)).toEqual(["test-model"]);
  });
});
