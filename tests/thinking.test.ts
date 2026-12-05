import { afterEach, describe, expect, test } from "bun:test";
import type { Server } from "bun";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type { LaunchSpec, ServerProcess, ServerSpawner } from "../src/adapters/inference-server.ts";
import { llamaServerAdapter } from "../src/adapters/llama-server.ts";
import { ConfigError, parseConfigYaml, type T3LocalConfig } from "../src/config.ts";
import { startProxyDaemon, type ProxyDaemon } from "../src/daemon/proxy.ts";
import { syncHarnesses } from "../src/sync/index.ts";

const cleanupQueue: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanupQueue.length > 0) {
    await cleanupQueue.pop()!();
  }
});

async function findFreePort(): Promise<number> {
  const srv = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response("ok") });
  const port = srv.port!;
  srv.stop(true);
  return port;
}

describe("thinking level config and llama-server flags", () => {
  test("parses thinking.effortMap, offMode, reasoningMode, and reasoningBudget", () => {
    const config = parseConfigYaml(`
profiles:
  qwen4:
    server: llama-server
    modelPath: /models/qwen4.gguf
    reasoning: true
    reasoningMode: on
    reasoningBudget: -1
    thinking:
      mode: effort
      efforts: [low, high, xhigh]
      defaultLevel: high
      effortMap:
        minimal: low
        medium: high
      offMode: chat_template_kwargs
`);

    const profile = config.profiles.qwen4!;
    expect(profile.reasoningMode).toBe("on");
    expect(profile.reasoningBudget).toBe(-1);
    expect(profile.thinking).toEqual({
      mode: "effort",
      efforts: ["low", "high", "xhigh"],
      defaultLevel: "high",
      effortMap: { minimal: "low", medium: "high" },
      offMode: "chat_template_kwargs",
    });

    const spec = llamaServerAdapter.buildLaunchSpec(profile, config);
    expect(spec.command).toContain("--reasoning");
    expect(spec.command[spec.command.indexOf("--reasoning") + 1]).toBe("on");
    expect(spec.command).toContain("--reasoning-budget");
    expect(spec.command[spec.command.indexOf("--reasoning-budget") + 1]).toBe("-1");
  });

  test("rejects invalid offMode, reasoningMode, and reasoningBudget", () => {
    expect(() =>
      parseConfigYaml(`
profiles:
  bad:
    server: llama-server
    modelPath: /models/bad.gguf
    thinking:
      offMode: bogus
`),
    ).toThrow(ConfigError);

    expect(() =>
      parseConfigYaml(`
profiles:
  bad:
    server: llama-server
    modelPath: /models/bad.gguf
    reasoningMode: maybe
`),
    ).toThrow(ConfigError);

    expect(() =>
      parseConfigYaml(`
profiles:
  bad:
    server: llama-server
    modelPath: /models/bad.gguf
    reasoningBudget: -2
`),
    ).toThrow(ConfigError);
  });
});

describe("thinking level harness sync", () => {
  test("hides off, minimal, and medium in Pi and exposes xhigh when configured for Qwen4", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-think-sync-"));
    cleanupQueue.push(() => fs.rm(dir, { recursive: true, force: true }));

    const config = parseConfigYaml(`
profiles:
  qwen4:
    server: tabby-api
    modelName: Qwen4-35B-A3B
    reasoning: true
    thinking:
      mode: effort
      efforts: [low, high, xhigh]
      defaultLevel: high
      effortMap:
        minimal: low
        medium: high
    compat:
      supportsReasoningEffort: true
      reasoningEffortMap:
        medium: high
`);

    const paths = {
      pi: path.join(dir, "pi.json"),
      opencode: path.join(dir, "opencode.json"),
      omp: path.join(dir, "omp.yml"),
    };

    await syncHarnesses({ config, paths, only: ["pi", "opencode", "omp"] });

    const pi = JSON.parse(await fs.readFile(paths.pi, "utf8")) as any;
    const piModel = pi.providers["t3-local"].models[0];
    expect(piModel.thinkingLevelMap).toEqual({
      off: null,
      minimal: null,
      low: "low",
      medium: null,
      high: "high",
      xhigh: "xhigh",
    });
    expect(piModel.compat.reasoningEffortMap).toBeUndefined();

    const opencode = JSON.parse(await fs.readFile(paths.opencode, "utf8")) as any;
    expect(opencode.provider["t3-local"].models.qwen4.variants).toEqual({
      low: { reasoningEffort: "low" },
      high: { reasoningEffort: "high" },
      xhigh: { reasoningEffort: "xhigh" },
    });
  });

  test("exposes off in Pi when off is explicitly listed and falls back to compat.reasoningEffortMap", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-think-off-"));
    cleanupQueue.push(() => fs.rm(dir, { recursive: true, force: true }));

    const config = parseConfigYaml(`
profiles:
  with-off:
    server: llama-server
    modelPath: /models/a.gguf
    reasoning: true
    thinking:
      efforts: [off, low, high, xhigh]
  legacy:
    server: llama-server
    modelPath: /models/b.gguf
    reasoning: true
    compat:
      reasoningEffortMap:
        medium: high
        xhigh: xhigh
`);

    const piPath = path.join(dir, "pi.json");
    await syncHarnesses({
      config,
      paths: { pi: piPath, opencode: path.join(dir, "oc.json"), omp: path.join(dir, "omp.yml") },
      only: ["pi"],
    });

    const pi = JSON.parse(await fs.readFile(piPath, "utf8")) as any;
    expect(pi.providers["t3-local"].models[0].thinkingLevelMap).toEqual({
      off: "off",
      minimal: null,
      low: "low",
      medium: null,
      high: "high",
      xhigh: "xhigh",
    });
    expect(pi.providers["t3-local"].models[1].thinkingLevelMap).toEqual({
      medium: "high",
      xhigh: "xhigh",
    });
  });
});

describe("ProxyDaemon thinking normalization", () => {
  test("injects defaultLevel, maps unsupported levels, and translates off payloads", async () => {
    const upstreamPort = await findFreePort();
    const receivedBodies: Array<Record<string, unknown>> = [];
    const activeServers = new Set<Server<undefined>>();

    const spawner: ServerSpawner = (spec: LaunchSpec): ServerProcess => {
      const targetUrl = new URL(spec.baseUrl);
      let resolveExited!: (code: number) => void;
      const exited = new Promise<number>((resolve) => {
        resolveExited = resolve;
      });
      const srv = Bun.serve({
        hostname: targetUrl.hostname,
        port: Number(targetUrl.port),
        async fetch(req) {
          const url = new URL(req.url);
          if (url.pathname === "/health") {
            return Response.json({ status: "ok" });
          }
          if (url.pathname === "/v1/chat/completions") {
            const json = (await req.json()) as Record<string, unknown>;
            receivedBodies.push(json);
            return Response.json({
              id: "chatcmpl-1",
              object: "chat.completion",
              model: json.model,
              choices: [{ index: 0, message: { role: "assistant", content: "ok" }, finish_reason: "stop" }],
            });
          }
          return new Response("not found", { status: 404 });
        },
      });
      activeServers.add(srv);
      return {
        pid: 12345,
        exited,
        kill() {
          srv.stop(true);
          activeServers.delete(srv);
          resolveExited(0);
        },
      };
    };

    const config: T3LocalConfig = parseConfigYaml(`
daemon:
  host: 127.0.0.1
  port: 0
servers:
  llamaServer:
    binaryPath: llama-server
    host: 127.0.0.1
    port: ${upstreamPort}
profiles:
  qwen4:
    server: llama-server
    modelPath: /models/qwen4.gguf
    reasoning: true
    thinking:
      efforts: [low, high, xhigh]
      defaultLevel: high
      effortMap:
        minimal: low
  qwen3:
    server: llama-server
    modelPath: /models/qwen3.gguf
    reasoning: true
    thinking:
      efforts: [off, low, high]
      offMode: chat_template_kwargs
  tabby-off:
    server: llama-server
    modelPath: /models/tabby-off.gguf
    reasoning: true
    thinking:
      efforts: [off, low, high]
      offMode: enable_thinking
`);

    const daemon: ProxyDaemon = startProxyDaemon({ config, spawner, pollIntervalMs: 5 });
    cleanupQueue.push(async () => {
      await daemon.stop();
      for (const srv of activeServers) srv.stop(true);
    });

    // 1. Omitted reasoning_effort gets defaultLevel ("high")
    await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "qwen4", messages: [{ role: "user", content: "hi" }] }),
    });

    // 2. Unsupported "medium" (not in effortMap or efforts) snaps to defaultLevel ("high")
    await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen4",
        reasoning_effort: "medium",
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    // 3. Mapped "minimal" translates to "low"
    await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen4",
        reasoning_effort: "minimal",
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    // 4. Explicit enable_thinking: false is not overwritten by defaultLevel
    await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen4",
        enable_thinking: false,
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    // 5. offMode: chat_template_kwargs translates "off"
    await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "qwen3",
        reasoning_effort: "off",
        chat_template_kwargs: { preserve_thinking: true },
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    // 6. offMode: enable_thinking translates "off"
    await fetch(`${daemon.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "tabby-off",
        reasoning_effort: "off",
        messages: [{ role: "user", content: "hi" }],
      }),
    });

    expect(receivedBodies[0]).toMatchObject({ model: "qwen4", reasoning_effort: "high" });
    expect(receivedBodies[1]).toMatchObject({ model: "qwen4", reasoning_effort: "high" });
    expect(receivedBodies[2]).toMatchObject({ model: "qwen4", reasoning_effort: "low" });
    expect(receivedBodies[3]).toMatchObject({ model: "qwen4", enable_thinking: false });
    expect(receivedBodies[3]!.reasoning_effort).toBeUndefined();
    expect(receivedBodies[4]).toMatchObject({
      model: "qwen3",
      chat_template_kwargs: { preserve_thinking: true, enable_thinking: false },
    });
    expect(receivedBodies[4]!.reasoning_effort).toBeUndefined();
    expect(receivedBodies[5]).toMatchObject({ model: "tabby-off", enable_thinking: false });
    expect(receivedBodies[5]!.reasoning_effort).toBeUndefined();
  });
});
