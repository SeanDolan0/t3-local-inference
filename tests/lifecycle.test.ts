import { afterEach, describe, expect, test } from "bun:test";
import type { Server } from "bun";
import type {
  LaunchSpec,
  ServerProcess,
  ServerSpawner,
} from "../src/adapters/inference-server.ts";
import { ConfigError, parseConfigYaml, type T3LocalConfig } from "../src/config.ts";
import {
  InferenceStartupError,
  SlotCoordinator,
  SwapQueueTimeoutError,
} from "../src/daemon/lifecycle.ts";
import { startProxyDaemon } from "../src/daemon/proxy.ts";

interface ControlledStreamHandle {
  emitChunk(text: string): void;
  close(): void;
}

interface LifecycleHarnessOptions {
  ignoreSigterm?: boolean;
  healthResponsesBeforeReady?: number;
  manualStreamGate?: boolean;
}

interface LifecycleHarness {
  spawner: ServerSpawner;
  events: string[];
  launchedSpecs: LaunchSpec[];
  killSignals: Array<{ profile: string; signal: number | NodeJS.Signals | undefined }>;
  pendingStreams: ControlledStreamHandle[];
  activeServerCount(): number;
  stopAll(): Promise<void>;
}

function createLifecycleHarness(
  options: LifecycleHarnessOptions = {},
): LifecycleHarness {
  const activeServers = new Set<Server<undefined>>();
  const events: string[] = [];
  const launchedSpecs: LaunchSpec[] = [];
  const killSignals: Array<{
    profile: string;
    signal: number | NodeJS.Signals | undefined;
  }> = [];
  const pendingStreams: ControlledStreamHandle[] = [];

  const spawner: ServerSpawner = (spec) => {
    launchedSpecs.push(spec);
    const aliasIdx = spec.command.indexOf("--alias");
    const profileLabel =
      aliasIdx !== -1 ? spec.command[aliasIdx + 1]! : `server-${launchedSpecs.length}`;
    events.push(`spawn:${profileLabel}`);

    const targetUrl = new URL(spec.baseUrl);
    const port = Number(targetUrl.port);
    let resolveExited!: (code: number) => void;
    const exited = new Promise<number>((resolve) => {
      resolveExited = resolve;
    });

    let healthCalls = 0;
    const neededFailures = options.healthResponsesBeforeReady ?? 0;

    const stubServer = Bun.serve({
      hostname: targetUrl.hostname,
      port,
      idleTimeout: 0,
      async fetch(req) {
        const reqUrl = new URL(req.url);
        if (req.method === "GET" && reqUrl.pathname === "/health") {
          healthCalls += 1;
          if (healthCalls <= neededFailures) {
            return Response.json({ error: { code: 503 } }, { status: 503 });
          }
          return Response.json({ status: "ok" });
        }

        if (req.method === "POST" && reqUrl.pathname === "/v1/chat/completions") {
          const body = (await req.json()) as {
            model: string;
            stream?: boolean;
            delayMs?: number;
            messages?: Array<{ content: string }>;
          };

          if (body.delayMs && body.delayMs > 0) {
            await Bun.sleep(body.delayMs);
          }

          if (body.stream) {
            const encoder = new TextEncoder();
            if (options.manualStreamGate) {
              let controllerRef!: ReadableStreamDefaultController<Uint8Array>;
              const stream = new ReadableStream<Uint8Array>({
                start(controller) {
                  controllerRef = controller;
                  controller.enqueue(
                    encoder.encode(
                      `data: ${JSON.stringify({ model: body.model, choices: [{ delta: { content: "start:" } }] })}\n\n`,
                    ),
                  );
                },
              });
              pendingStreams.push({
                emitChunk(text: string) {
                  controllerRef.enqueue(
                    encoder.encode(
                      `data: ${JSON.stringify({ model: body.model, choices: [{ delta: { content: text } }] })}\n\n`,
                    ),
                  );
                },
                close() {
                  controllerRef.enqueue(encoder.encode("data: [DONE]\n\n"));
                  controllerRef.close();
                },
              });
              return new Response(stream, {
                headers: { "content-type": "text/event-stream; charset=utf-8" },
              });
            }

            const stream = new ReadableStream<Uint8Array>({
              async start(controller) {
                controller.enqueue(
                  encoder.encode(
                    `data: ${JSON.stringify({ model: body.model, choices: [{ delta: { content: "chunk" } }] })}\n\n`,
                  ),
                );
                await Bun.sleep(10);
                controller.enqueue(encoder.encode("data: [DONE]\n\n"));
                controller.close();
              },
            });
            return new Response(stream, {
              headers: { "content-type": "text/event-stream; charset=utf-8" },
            });
          }

          return Response.json({
            id: `chatcmpl-${profileLabel}`,
            object: "chat.completion",
            model: body.model,
            choices: [
              {
                index: 0,
                message: {
                  role: "assistant",
                  content: `${profileLabel}:${body.messages?.[0]?.content ?? ""}`,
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

    let stopped = false;
    const proc: ServerProcess = {
      pid: 50000 + launchedSpecs.length,
      exited,
      kill(signal) {
        killSignals.push({ profile: profileLabel, signal });
        events.push(`kill:${profileLabel}:${signal ?? "SIGTERM"}`);
        if (options.ignoreSigterm && signal === "SIGTERM") {
          return;
        }
        if (!stopped) {
          stopped = true;
          stubServer.stop(true);
          activeServers.delete(stubServer);
          events.push(`exit:${profileLabel}`);
          resolveExited(0);
        }
      },
    };
    return proc;
  };

  return {
    spawner,
    events,
    launchedSpecs,
    killSignals,
    pendingStreams,
    activeServerCount: () => activeServers.size,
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

function makeMultiProfileConfig(
  llamaPort: number,
  overrides: Partial<T3LocalConfig["daemon"]> = {},
): T3LocalConfig {
  return {
    daemon: {
      host: "127.0.0.1",
      port: 0,
      startupTimeoutMs: 5_000,
      idleTimeoutMs: 900_000,
      queueTimeoutMs: 30_000,
      stopGraceMs: 5_000,
      ...overrides,
    },
    servers: {
      llamaServer: {
        binaryPath: "llama-server",
        host: "127.0.0.1",
        port: llamaPort,
      },
    },
    profiles: {
      "model-a": {
        id: "model-a",
        server: "llama-server",
        modelPath: "/models/model-a.gguf",
        alias: "model-a",
      },
      "model-b": {
        id: "model-b",
        server: "llama-server",
        modelPath: "/models/model-b.gguf",
        alias: "model-b",
      },
      "model-c": {
        id: "model-c",
        server: "llama-server",
        modelPath: "/models/model-c.gguf",
        alias: "model-c",
      },
      "pinned-a": {
        id: "pinned-a",
        server: "llama-server",
        modelPath: "/models/pinned-a.gguf",
        alias: "pinned-a",
        pin: true,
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

describe("daemon lifecycle config validation", () => {
  test("parses idleTimeoutMs, queueTimeoutMs, stopGraceMs, preloadModel, and profile pin", () => {
    const cfg = parseConfigYaml(`
daemon:
  idleTimeoutMs: 0
  queueTimeoutMs: 12000
  stopGraceMs: 2500
  preloadModel: coder
profiles:
  coder:
    server: llama-server
    modelPath: /models/coder.gguf
    pin: true
`);

    expect(cfg.daemon.idleTimeoutMs).toBe(0);
    expect(cfg.daemon.queueTimeoutMs).toBe(12_000);
    expect(cfg.daemon.stopGraceMs).toBe(2_500);
    expect(cfg.daemon.preloadModel).toBe("coder");
    expect(cfg.profiles.coder?.pin).toBe(true);
  });

  test("applies lifecycle defaults and rejects invalid timeouts or unknown preloadModel", () => {
    const defaultsCfg = parseConfigYaml(`
profiles:
  coder:
    server: llama-server
    modelPath: /models/coder.gguf
`);
    expect(defaultsCfg.daemon.idleTimeoutMs).toBe(900_000);
    expect(defaultsCfg.daemon.queueTimeoutMs).toBe(30_000);
    expect(defaultsCfg.daemon.stopGraceMs).toBe(5_000);
    expect(defaultsCfg.daemon.preloadModel).toBeUndefined();

    expect(() =>
      parseConfigYaml(`
daemon:
  preloadModel: does-not-exist
profiles:
  coder:
    server: llama-server
    modelPath: /models/coder.gguf
`),
    ).toThrow(ConfigError);

    expect(() =>
      parseConfigYaml(`
daemon:
  idleTimeoutMs: -1
profiles:
  coder:
    server: llama-server
    modelPath: /models/coder.gguf
`),
    ).toThrow(ConfigError);

    expect(() =>
      parseConfigYaml(`
daemon:
  queueTimeoutMs: 0
profiles:
  coder:
    server: llama-server
    modelPath: /models/coder.gguf
`),
    ).toThrow(ConfigError);
  });
});

describe("SlotCoordinator single-slot swapping, queueing, pinning, and idle unloading", () => {
  test("single-slot swap stops active server before launching target and escalates to SIGKILL after stopGraceMs", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ ignoreSigterm: true });
    const config = makeMultiProfileConfig(llamaPort, { stopGraceMs: 40 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const resA = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        messages: [{ role: "user", content: "one" }],
      }),
    });
    expect(resA.status).toBe(200);
    const jsonA = (await resA.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(jsonA.choices[0]?.message.content).toBe("model-a:one");
    expect(harness.activeServerCount()).toBe(1);

    const resB = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-b",
        messages: [{ role: "user", content: "two" }],
      }),
    });
    expect(resB.status).toBe(200);
    const jsonB = (await resB.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(jsonB.choices[0]?.message.content).toBe("model-b:two");
    expect(harness.activeServerCount()).toBe(1);
    expect(daemon.coordinator.currentProfileId).toBe("model-b");

    // Verify strict ordering: model-a exited before model-b spawned, with SIGTERM -> SIGKILL escalation.
    expect(harness.events).toEqual([
      "spawn:model-a",
      "kill:model-a:SIGTERM",
      "kill:model-a:SIGKILL",
      "exit:model-a",
      "spawn:model-b",
    ]);
  });

  test("concurrent same-model requests share the active server without swapping or queueing", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ manualStreamGate: true });
    const config = makeMultiProfileConfig(llamaPort);
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const req1 = fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        stream: true,
        messages: [{ role: "user", content: "1" }],
      }),
    });
    const req2 = fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        stream: true,
        messages: [{ role: "user", content: "2" }],
      }),
    });

    const [res1, res2] = await Promise.all([req1, req2]);
    expect(res1.status).toBe(200);
    expect(res2.status).toBe(200);
    expect(harness.launchedSpecs).toHaveLength(1);

    const reader1 = res1.body!.getReader();
    const reader2 = res2.body!.getReader();
    await Promise.all([reader1.read(), reader2.read()]);

    expect(daemon.coordinator.getStatus().inFlight).toBe(2);
    expect(daemon.coordinator.getStatus().queuedCount).toBe(0);

    for (const handle of harness.pendingStreams) {
      handle.close();
    }

    while (!(await reader1.read()).done) {}
    while (!(await reader2.read()).done) {}

    expect(daemon.coordinator.getStatus().inFlight).toBe(0);
    expect(harness.launchedSpecs).toHaveLength(1);
  });

  test("queues different-model request while SSE stream is active and swaps only AFTER SSE finishes", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ manualStreamGate: true });
    const config = makeMultiProfileConfig(llamaPort, { queueTimeoutMs: 5_000 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const sseRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        stream: true,
        messages: [{ role: "user", content: "stream" }],
      }),
    });
    expect(sseRes.status).toBe(200);
    const reader = sseRes.body!.getReader();
    const firstChunk = await reader.read();
    expect(firstChunk.done).toBe(false);
    expect(daemon.coordinator.getStatus().inFlight).toBe(1);

    // Request model-b while model-a SSE stream is still open.
    let modelBSettled = false;
    const modelBPromise = fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-b",
        stream: false,
        messages: [{ role: "user", content: "after-sse" }],
      }),
    }).then((res) => {
      modelBSettled = true;
      return res;
    });

    await Bun.sleep(50);
    expect(modelBSettled).toBe(false);
    expect(daemon.coordinator.getStatus().queuedCount).toBe(1);
    expect(harness.events).toEqual(["spawn:model-a"]);

    // Emit one more SSE chunk while model-b is still queued to prove stream remains live.
    harness.pendingStreams[0]!.emitChunk("more");
    const secondChunk = await reader.read();
    expect(new TextDecoder().decode(secondChunk.value)).toContain("more");
    expect(harness.events).toEqual(["spawn:model-a"]);

    // Finish SSE stream; swap to model-b must happen only now.
    harness.pendingStreams[0]!.close();
    while (!(await reader.read()).done) {}

    const resB = await modelBPromise;
    expect(resB.status).toBe(200);
    const jsonB = (await resB.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(jsonB.choices[0]?.message.content).toBe("model-b:after-sse");
    expect(harness.events).toEqual([
      "spawn:model-a",
      "kill:model-a:SIGTERM",
      "exit:model-a",
      "spawn:model-b",
    ]);
  });

  test("releases lease when client aborts SSE stream so queued swap proceeds immediately", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ manualStreamGate: true });
    const config = makeMultiProfileConfig(llamaPort, { queueTimeoutMs: 5_000 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const ac = new AbortController();
    const sseRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      signal: ac.signal,
      body: JSON.stringify({
        model: "model-a",
        stream: true,
        messages: [{ role: "user", content: "abort-me" }],
      }),
    });
    expect(sseRes.status).toBe(200);
    const reader = sseRes.body!.getReader();
    await reader.read();
    expect(daemon.coordinator.getStatus().inFlight).toBe(1);

    const modelBPromise = fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-b",
        stream: false,
        messages: [{ role: "user", content: "after-abort" }],
      }),
    });

    await Bun.sleep(30);
    expect(daemon.coordinator.getStatus().queuedCount).toBe(1);

    // Abort client SSE stream; lease must release and trigger swap to model-b.
    ac.abort();

    const resB = await modelBPromise;
    expect(resB.status).toBe(200);
    const jsonB = (await resB.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(jsonB.choices[0]?.message.content).toBe("model-b:after-abort");
    expect(daemon.coordinator.getStatus().inFlight).toBe(0);
  });

  test("returns HTTP 503 OpenAI error JSON when swap queue times out", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ manualStreamGate: true });
    const config = makeMultiProfileConfig(llamaPort, { queueTimeoutMs: 50 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const sseRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        stream: true,
        messages: [{ role: "user", content: "hold" }],
      }),
    });
    expect(sseRes.status).toBe(200);
    const reader = sseRes.body!.getReader();
    await reader.read();

    const resB = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-b",
        messages: [{ role: "user", content: "timeout" }],
      }),
    });
    expect(resB.status).toBe(503);
    const err = (await resB.json()) as {
      error: { code: string; type: string; message: string };
    };
    expect(err.error.code).toBe("queue_timeout");
    expect(err.error.type).toBe("server_error");
    expect(err.error.message).toContain("model-b");

    // Active model-a stream must still finish cleanly.
    expect(daemon.coordinator.currentProfileId).toBe("model-a");
    harness.pendingStreams[0]!.close();
    while (!(await reader.read()).done) {}
    expect(daemon.coordinator.getStatus().inFlight).toBe(0);
  });

  test("unloads active server after idleTimeoutMs when unpinned", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness();
    const config = makeMultiProfileConfig(llamaPort, { idleTimeoutMs: 60 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const res = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        messages: [{ role: "user", content: "idle-check" }],
      }),
    });
    expect(res.status).toBe(200);
    await res.json();

    expect(daemon.coordinator.state).toBe("ready");
    expect(harness.activeServerCount()).toBe(1);

    await Bun.sleep(110);
    expect(daemon.coordinator.state).toBe("cold");
    expect(daemon.coordinator.currentProfileId).toBeNull();
    expect(harness.activeServerCount()).toBe(0);
    expect(harness.events).toEqual([
      "spawn:model-a",
      "kill:model-a:SIGTERM",
      "exit:model-a",
    ]);
  });

  test("profile pin and runtime setPinned override prevent idle unloading until unpinned", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness();
    const config = makeMultiProfileConfig(llamaPort, { idleTimeoutMs: 50 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    // 1. Profile-level pin (`pin: true`) prevents idle unload.
    const pinnedRes = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "pinned-a",
        messages: [{ role: "user", content: "stay" }],
      }),
    });
    expect(pinnedRes.status).toBe(200);
    await pinnedRes.json();

    await Bun.sleep(90);
    expect(daemon.coordinator.state).toBe("ready");
    expect(daemon.coordinator.currentProfileId).toBe("pinned-a");
    expect(daemon.coordinator.getStatus().pinned).toBe(true);

    // 2. Runtime pin prevents idle unload on an unpinned profile until setPinned(false).
    daemon.coordinator.setPinned(true);
    const resA = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        messages: [{ role: "user", content: "runtime-pin" }],
      }),
    });
    expect(resA.status).toBe(200);
    await resA.json();

    await Bun.sleep(90);
    expect(daemon.coordinator.state).toBe("ready");
    expect(daemon.coordinator.currentProfileId).toBe("model-a");
    expect(daemon.coordinator.getStatus().runtimePinned).toBe(true);

    // Clearing runtime pin starts the idle timer and unloads after idleTimeoutMs.
    daemon.coordinator.setPinned(false);
    expect(daemon.coordinator.getStatus().pinned).toBe(false);
    await Bun.sleep(90);
    expect(daemon.coordinator.state).toBe("cold");
    expect(daemon.coordinator.currentProfileId).toBeNull();
  });

  test("preloadModel warm-starts at daemon startup and reuses warm server on first request", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ healthResponsesBeforeReady: 2 });
    const config = makeMultiProfileConfig(llamaPort, { preloadModel: "model-a" });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    expect(daemon.preloadPromise).not.toBeNull();
    await daemon.preloadPromise;

    expect(daemon.coordinator.state).toBe("ready");
    expect(daemon.coordinator.currentProfileId).toBe("model-a");
    expect(harness.launchedSpecs).toHaveLength(1);

    const res = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        messages: [{ role: "user", content: "warm" }],
      }),
    });
    expect(res.status).toBe(200);
    const json = (await res.json()) as {
      choices: Array<{ message: { content: string } }>;
    };
    expect(json.choices[0]?.message.content).toBe("model-a:warm");
    expect(harness.launchedSpecs).toHaveLength(1);
  });

  test("SlotCoordinator control methods (load, unload, getStatus) and clean shutdown", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness();
    const config = makeMultiProfileConfig(llamaPort, { queueTimeoutMs: 5_000 });
    const coordinator = new SlotCoordinator({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await coordinator.shutdown();
      await harness.stopAll();
    });

    expect(coordinator.getStatus()).toMatchObject({
      state: "cold",
      activeProfile: null,
      inFlight: 0,
      queuedCount: 0,
      pinned: false,
    });

    await coordinator.load(config.profiles["model-a"]!);
    expect(coordinator.getStatus()).toMatchObject({
      state: "ready",
      activeProfile: "model-a",
      inFlight: 0,
    });

    await coordinator.unload();
    expect(coordinator.getStatus().state).toBe("cold");
    expect(harness.activeServerCount()).toBe(0);

    // Shutdown rejects queued waiters cleanly and cancels idle timer.
    const lease = await coordinator.acquire(config.profiles["model-a"]!);
    const queuedSwap = coordinator.acquire(config.profiles["model-b"]!);
    await Bun.sleep(10);
    expect(coordinator.getStatus().queuedCount).toBe(1);

    const shutdownPromise = coordinator.shutdown();
    await expect(queuedSwap).rejects.toThrow(InferenceStartupError);
    await shutdownPromise;
    lease.release();
    expect(harness.activeServerCount()).toBe(0);
  });

  test("SwapQueueTimeoutError preserves profileId and timeoutMs", () => {
    const err = new SwapQueueTimeoutError("model-b", 1234);
    expect(err.name).toBe("SwapQueueTimeoutError");
    expect(err.profileId).toBe("model-b");
    expect(err.timeoutMs).toBe(1234);
  });

  test("idleTimeoutMs: 0 disables idle auto-unload and same-model requests reset idle timer", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness();
    const zeroConfig = makeMultiProfileConfig(llamaPort, { idleTimeoutMs: 0 });
    const zeroDaemon = startProxyDaemon({
      config: zeroConfig,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await zeroDaemon.stop();
      await harness.stopAll();
    });

    await zeroDaemon.coordinator.load(zeroConfig.profiles["model-a"]!);
    await Bun.sleep(60);
    expect(zeroDaemon.coordinator.state).toBe("ready");
    await zeroDaemon.stop();

    // Verify a request mid-countdown resets the idle timer rather than unloading early.
    const timedConfig = makeMultiProfileConfig(llamaPort, { idleTimeoutMs: 80 });
    const timedDaemon = startProxyDaemon({
      config: timedConfig,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(() => timedDaemon.stop());

    await timedDaemon.coordinator.load(timedConfig.profiles["model-a"]!);
    await Bun.sleep(45);
    const lease = await timedDaemon.coordinator.acquire(
      timedConfig.profiles["model-a"]!,
    );
    await Bun.sleep(50);
    expect(timedDaemon.coordinator.state).toBe("ready");
    lease.release();
    await Bun.sleep(110);
    expect(timedDaemon.coordinator.state).toBe("cold");
  });

  test("processes queued different-model swaps in strict FIFO order", async () => {
    const llamaPort = await findFreePort();
    const harness = createLifecycleHarness({ manualStreamGate: true });
    const config = makeMultiProfileConfig(llamaPort, { queueTimeoutMs: 5_000 });
    const daemon = startProxyDaemon({
      config,
      spawner: harness.spawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await harness.stopAll();
    });

    const resA = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        stream: true,
        messages: [{ role: "user", content: "a" }],
      }),
    });
    const readerA = resA.body!.getReader();
    await readerA.read();

    const pB = fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-b",
        messages: [{ role: "user", content: "b" }],
      }),
    });
    await Bun.sleep(10);

    const pC = fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-c",
        messages: [{ role: "user", content: "c" }],
      }),
    });
    await Bun.sleep(10);
    expect(daemon.coordinator.getStatus().queuedCount).toBe(2);

    harness.pendingStreams[0]!.close();
    while (!(await readerA.read()).done) {}

    const [resB, resC] = await Promise.all([pB, pC]);
    expect(resB.status).toBe(200);
    expect(resC.status).toBe(200);

    const spawnOrder = harness.events.filter((e) => e.startsWith("spawn:"));
    expect(spawnOrder).toEqual(["spawn:model-a", "spawn:model-b", "spawn:model-c"]);
  });

  test("tracks unhealthy state on unexpected process exit and records lastActivityAt", async () => {
    const llamaPort = await findFreePort();
    const config = makeMultiProfileConfig(llamaPort, { idleTimeoutMs: 0 });
    const procs: Array<{ kill(sig?: number | NodeJS.Signals): void }> = [];
    const baseHarness = createLifecycleHarness();

    const daemon = startProxyDaemon({
      config,
      pollIntervalMs: 5,
      spawner: (spec) => {
        const proc = baseHarness.spawner(spec);
        procs.push(proc);
        return proc;
      },
    });
    cleanupQueue.push(async () => {
      await daemon.stop();
      await baseHarness.stopAll();
    });

    expect(daemon.coordinator.getStatus().lastActivityAt).toBeNull();

    const res = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        messages: [{ role: "user", content: "hi" }],
      }),
    });
    expect(res.status).toBe(200);
    const statusAfterLoad = daemon.coordinator.getStatus();
    expect(statusAfterLoad.state).toBe("ready");
    expect(statusAfterLoad.lastActivityAt).not.toBeNull();

    // Simulate an unexpected server crash while ready.
    procs[0]!.kill("SIGKILL");
    await Bun.sleep(15);
    expect(daemon.coordinator.getStatus().state).toBe("unhealthy");

    // Subsequent request recovers cleanly back to ready.
    const retry = await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "model-a",
        messages: [{ role: "user", content: "recover" }],
      }),
    });
    expect(retry.status).toBe(200);
    expect(daemon.coordinator.getStatus().state).toBe("ready");
  });
});
