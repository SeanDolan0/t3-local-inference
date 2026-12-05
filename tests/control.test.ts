import { afterEach, describe, expect, test } from "bun:test";
import type { Server } from "bun";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import type {
  LaunchSpec,
  ServerProcess,
  ServerSpawner,
} from "../src/adapters/inference-server.ts";
import { runCli, type CliIo } from "../src/cli.ts";
import type { T3LocalConfig } from "../src/config.ts";
import type { ControlStatus } from "../src/daemon/control.ts";
import { startProxyDaemon, type ProxyDaemon } from "../src/daemon/proxy.ts";

interface ControlHarnessOptions {
  healthResponsesBeforeReady?: number;
}

interface ControlHarness {
  spawner: ServerSpawner;
  launchedSpecs: LaunchSpec[];
  activeServerCount(): number;
  stopAll(): Promise<void>;
}

function createControlHarness(
  options: ControlHarnessOptions = {},
): ControlHarness {
  const activeServers = new Set<Server<undefined>>();
  const launchedSpecs: LaunchSpec[] = [];

  const spawner: ServerSpawner = (spec) => {
    launchedSpecs.push(spec);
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
        return new Response("Not found", { status: 404 });
      },
    });

    activeServers.add(stubServer);

    let stopped = false;
    const proc: ServerProcess = {
      pid: 60_000 + launchedSpecs.length,
      exited,
      kill() {
        if (stopped) return;
        stopped = true;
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
    activeServerCount: () => activeServers.size,
    async stopAll() {
      for (const server of activeServers) {
        server.stop(true);
      }
      activeServers.clear();
    },
  };
}

async function findFreePort(): Promise<number> {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    fetch() {
      return new Response("ok");
    },
  });
  const port = server.port!;
  server.stop(true);
  return port;
}

function makeControlConfig(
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

async function startTestDaemon(
  options: ControlHarnessOptions & {
    overrides?: Partial<T3LocalConfig["daemon"]>;
  } = {},
): Promise<{ daemon: ProxyDaemon; harness: ControlHarness }> {
  const llamaPort = await findFreePort();
  const harness = createControlHarness(options);
  const daemon = startProxyDaemon({
    config: makeControlConfig(llamaPort, options.overrides),
    spawner: harness.spawner,
    pollIntervalMs: 5,
  });
  cleanupQueue.push(async () => {
    await daemon.stop();
    await harness.stopAll();
  });
  return { daemon, harness };
}

interface CliResult {
  code: number;
  stdout: string[];
  stderr: string[];
  out: string;
  err: string;
}

async function run(args: string[]): Promise<CliResult> {
  const stdout: string[] = [];
  const stderr: string[] = [];
  const io: CliIo = {
    stdout: (line) => stdout.push(line),
    stderr: (line) => stderr.push(line),
  };
  const result = await runCli(args, io);
  return {
    code: typeof result === "number" ? result : -1,
    stdout,
    stderr,
    out: stdout.join("\n"),
    err: stderr.join("\n"),
  };
}

describe("t3-local control CLI against a live Proxy Daemon", () => {
  test("status prints state, active Model, pin state, request counts, and idle info", async () => {
    const { daemon } = await startTestDaemon();

    const result = await run(["status", "--url", daemon.url]);
    expect(result.code).toBe(0);
    expect(result.err).toBe("");
    expect(result.out).toContain(`Proxy Daemon: ${daemon.url}`);
    expect(result.out).toContain("State: cold");
    expect(result.out).toContain("Active Model: none");
    expect(result.out).toContain("Target Model: none");
    expect(result.out).toContain("Pinned: no");
    expect(result.out).toContain("In-flight Requests: 0");
    expect(result.out).toContain("Queued Requests: 0");
    expect(result.out).toContain("Idle Timeout:");
    expect(result.out).toContain("Profiles: model-a, model-b, pinned-a");
  });

  test("status --json emits SlotStatus plus configured profile IDs", async () => {
    const { daemon } = await startTestDaemon();

    const result = await run(["status", "--url", daemon.url, "--json"]);
    expect(result.code).toBe(0);
    expect(result.err).toBe("");

    const status = JSON.parse(result.out) as ControlStatus;
    expect(status.state).toBe("cold");
    expect(status.activeProfile).toBeNull();
    expect(status.targetProfile).toBeNull();
    expect(status.pinned).toBe(false);
    expect(status.runtimePinned).toBe(false);
    expect(status.inFlight).toBe(0);
    expect(status.queuedCount).toBe(0);
    expect(status.idleRemainingMs).toBeNull();
    expect(status.profiles).toEqual(["model-a", "model-b", "pinned-a"]);
  });

  test("load warms a Model and unload stops the active Inference Server", async () => {
    const { daemon, harness } = await startTestDaemon();

    const loaded = await run(["load", "model-a", "--url", daemon.url]);
    expect(loaded.code).toBe(0);
    expect(loaded.err).toBe("");
    expect(loaded.out).toContain("Loaded 'model-a'");
    expect(loaded.out).toContain("State: ready");
    expect(loaded.out).toContain("Active Model: model-a");
    expect(harness.launchedSpecs).toHaveLength(1);
    expect(harness.activeServerCount()).toBe(1);

    const statusResult = await run(["status", "--url", daemon.url, "--json"]);
    const status = JSON.parse(statusResult.out) as ControlStatus;
    expect(status.state).toBe("ready");
    expect(status.activeProfile).toBe("model-a");
    expect(status.idleRemainingMs).not.toBeNull();

    const unloaded = await run(["unload", "--url", daemon.url]);
    expect(unloaded.code).toBe(0);
    expect(unloaded.err).toBe("");
    expect(unloaded.out).toContain("Unloaded active Inference Server");
    expect(unloaded.out).toContain("State: cold");
    expect(unloaded.out).toContain("Active Model: none");
    expect(harness.activeServerCount()).toBe(0);

    const finalStatus = await run(["status", "--url", daemon.url, "--json"]);
    expect((JSON.parse(finalStatus.out) as ControlStatus).activeProfile).toBeNull();
  });

  test("load swaps from one Model to another in the single slot", async () => {
    const { daemon, harness } = await startTestDaemon();

    expect((await run(["load", "model-a", "--url", daemon.url])).code).toBe(0);
    const swapped = await run(["load", "model-b", "--url", daemon.url]);
    expect(swapped.code).toBe(0);
    expect(swapped.out).toContain("Loaded 'model-b'");
    expect(swapped.out).toContain("Active Model: model-b");
    expect(harness.launchedSpecs).toHaveLength(2);
    expect(harness.activeServerCount()).toBe(1);
  });

  test("pin and unpin toggle the runtime pin state", async () => {
    const { daemon } = await startTestDaemon();

    const pinned = await run(["pin", "--url", daemon.url]);
    expect(pinned.code).toBe(0);
    expect(pinned.err).toBe("");
    expect(pinned.out).toContain("Pinned active Inference Server");
    expect(pinned.out).toContain("Pinned: yes (runtime)");

    const pinnedStatus = JSON.parse(
      (await run(["status", "--url", daemon.url, "--json"])).out,
    ) as ControlStatus;
    expect(pinnedStatus.pinned).toBe(true);
    expect(pinnedStatus.runtimePinned).toBe(true);

    const unpinned = await run(["unpin", "--url", daemon.url]);
    expect(unpinned.code).toBe(0);
    expect(unpinned.err).toBe("");
    expect(unpinned.out).toContain("Unpinned active Inference Server");
    expect(unpinned.out).toContain("Pinned: no");

    const unpinnedStatus = JSON.parse(
      (await run(["status", "--url", daemon.url, "--json"])).out,
    ) as ControlStatus;
    expect(unpinnedStatus.pinned).toBe(false);
    expect(unpinnedStatus.runtimePinned).toBe(false);
  });

  test("--config resolves the daemon URL when --url is omitted", async () => {
    const { daemon } = await startTestDaemon();
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), "t3-local-control-"));
    cleanupQueue.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    const configPath = path.join(tmpDir, "config.yaml");
    await Bun.write(
      configPath,
      `
daemon:
  host: 127.0.0.1
  port: ${daemon.port}
profiles:
  model-a:
    server: llama-server
    modelPath: /models/model-a.gguf
`,
    );

    const result = await run(["status", "--config", configPath]);
    expect(result.code).toBe(0);
    expect(result.out).toContain(
      `Proxy Daemon: http://127.0.0.1:${daemon.port}`,
    );
    expect(result.out).toContain("Profiles: model-a");
  });

  test("load reports an unknown Model ID on stderr and exits 1", async () => {
    const { daemon, harness } = await startTestDaemon();

    const result = await run(["load", "does-not-exist", "--url", daemon.url]);
    expect(result.code).toBe(1);
    expect(result.stdout).toHaveLength(0);
    expect(result.err).toContain("Unknown model 'does-not-exist'");
    expect(harness.launchedSpecs).toHaveLength(0);
  });

  test("all control commands report an unreachable daemon on stderr and exit 1", async () => {
    const port = await findFreePort();
    const url = `http://127.0.0.1:${port}`;

    const commands: string[][] = [
      ["status", "--url", url],
      ["load", "model-a", "--url", url],
      ["unload", "--url", url],
      ["pin", "--url", url],
      ["unpin", "--url", url],
    ];

    for (const command of commands) {
      const result = await run(command);
      expect(result.code).toBe(1);
      expect(result.stdout).toHaveLength(0);
      expect(result.err).toContain("Proxy Daemon is unreachable");
      expect(result.err).toContain(url);
    }
  });
});

describe("Proxy Daemon control endpoints", () => {
  test("status includes SlotStatus fields and configured profile IDs", async () => {
    const { daemon } = await startTestDaemon();

    const response = await fetch(`${daemon.url}/_t3-local/status`);
    expect(response.status).toBe(200);
    const status = (await response.json()) as ControlStatus;
    expect(status.state).toBe("cold");
    expect(status.activeProfile).toBeNull();
    expect(status.profiles).toEqual(["model-a", "model-b", "pinned-a"]);
  });

  test("load rejects unknown Models with 404 and malformed pin bodies with 400", async () => {
    const { daemon } = await startTestDaemon();

    const unknown = await fetch(`${daemon.url}/_t3-local/load`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "missing" }),
    });
    expect(unknown.status).toBe(404);
    const unknownBody = (await unknown.json()) as {
      error: { code: string; message: string };
    };
    expect(unknownBody.error.code).toBe("model_not_found");
    expect(unknownBody.error.message).toContain("Unknown model 'missing'");

    const badPin = await fetch(`${daemon.url}/_t3-local/pin`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ pinned: "yes" }),
    });
    expect(badPin.status).toBe(400);

    const badJson = await fetch(`${daemon.url}/_t3-local/load`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "not-json",
    });
    expect(badJson.status).toBe(400);
  });

  test("load returns 502 when the Inference Server fails to start", async () => {
    const llamaPort = await findFreePort();
    const failingSpawner: ServerSpawner = () => {
      let resolveExited!: (code: number) => void;
      const exited = new Promise<number>((resolve) => {
        resolveExited = resolve;
      });
      queueMicrotask(() => resolveExited(1));
      return {
        pid: 99999,
        exited,
        kill() {},
      };
    };

    const daemon = startProxyDaemon({
      config: makeControlConfig(llamaPort),
      spawner: failingSpawner,
      pollIntervalMs: 5,
    });
    cleanupQueue.push(() => daemon.stop());

    const response = await fetch(`${daemon.url}/_t3-local/load`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "model-a" }),
    });
    expect(response.status).toBe(502);
    const body = (await response.json()) as {
      error: { code: string; message: string };
    };
    expect(body.error.code).toBe("server_startup_failed");
    expect(body.error.message).toContain("exited before readiness");
  });
});
