import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import {
  defaultServerSpawner,
  getInferenceServerAdapter,
  type InferenceServerAdapter,
  type LaunchSpec,
  type ServerProcess,
  type ServerSpawner,
} from "../adapters/inference-server.ts";

export type SlotState = "cold" | "starting" | "ready";

export interface SlotCoordinatorOptions {
  config: T3LocalConfig;
  spawner?: ServerSpawner;
  fetchImpl?: typeof fetch;
  pollIntervalMs?: number;
  stopGraceMs?: number;
}

/** Raised when launching or reaching readiness on an Inference Server fails. */
export class InferenceStartupError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InferenceStartupError";
  }
}

async function stopProcess(proc: ServerProcess, graceMs: number): Promise<void> {
  proc.kill("SIGTERM");
  const exitedCleanly = await Promise.race([
    proc.exited.then(() => true),
    Bun.sleep(graceMs).then(() => false),
  ]);
  if (!exitedCleanly) {
    proc.kill("SIGKILL");
    await proc.exited;
  }
}

async function waitForServerReady(params: {
  spec: LaunchSpec;
  proc: ServerProcess;
  adapter: InferenceServerAdapter;
  fetchImpl: typeof fetch;
  timeoutMs: number;
  pollIntervalMs: number;
}): Promise<void> {
  const deadline = Date.now() + params.timeoutMs;
  let earlyExitCode: number | undefined;
  let exited = false;

  void params.proc.exited.then((code) => {
    exited = true;
    earlyExitCode = code;
  });

  while (Date.now() < deadline) {
    if (exited) {
      throw new InferenceStartupError(
        `Inference Server exited before readiness with code ${earlyExitCode ?? "unknown"}`,
      );
    }

    try {
      const response = await params.fetchImpl(params.spec.healthUrl);
      if (await params.adapter.isReady(response)) {
        return;
      }
    } catch {
      // Connection refused is expected until the child process binds its port.
    }

    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) break;
    await Bun.sleep(Math.min(params.pollIntervalMs, remainingMs));
  }

  throw new InferenceStartupError(
    `Inference Server did not become ready within ${params.timeoutMs}ms`,
  );
}

/**
 * Coordinates cold-start launching and shutdown for the active Inference Server.
 */
export class SlotCoordinator {
  private readonly config: T3LocalConfig;
  private readonly spawner: ServerSpawner;
  private readonly fetchImpl: typeof fetch;
  private readonly pollIntervalMs: number;
  private readonly stopGraceMs: number;

  private activeProfileId: string | null = null;
  private activeSpec: LaunchSpec | null = null;
  private activeProcess: ServerProcess | null = null;
  private startingPromise: Promise<LaunchSpec> | null = null;
  private startingProfileId: string | null = null;

  constructor(options: SlotCoordinatorOptions) {
    this.config = options.config;
    this.spawner = options.spawner ?? defaultServerSpawner;
    this.fetchImpl = options.fetchImpl ?? fetch;
    this.pollIntervalMs = options.pollIntervalMs ?? 100;
    this.stopGraceMs = options.stopGraceMs ?? 5_000;
  }

  get state(): SlotState {
    if (this.startingPromise) return "starting";
    if (this.activeSpec) return "ready";
    return "cold";
  }

  get currentProfileId(): string | null {
    return this.activeProfileId;
  }

  async ensureReady(profile: LaunchProfile): Promise<LaunchSpec> {
    if (this.activeProfileId === profile.id && this.activeSpec) {
      return this.activeSpec;
    }

    if (this.startingPromise && this.startingProfileId === profile.id) {
      return this.startingPromise;
    }

    if (this.activeProfileId !== null || this.startingPromise !== null) {
      throw new InferenceStartupError(
        `Another Launch Profile (${this.activeProfileId ?? this.startingProfileId}) is already active; swapping is not yet enabled`,
      );
    }

    this.startingProfileId = profile.id;
    const launchPromise = this.launchCold(profile);
    this.startingPromise = launchPromise;

    try {
      return await launchPromise;
    } finally {
      this.startingPromise = null;
      this.startingProfileId = null;
    }
  }

  private async launchCold(profile: LaunchProfile): Promise<LaunchSpec> {
    const adapter = getInferenceServerAdapter(profile.server);
    const spec = adapter.buildLaunchSpec(profile, this.config);
    const proc = this.spawner(spec);

    try {
      await waitForServerReady({
        spec,
        proc,
        adapter,
        fetchImpl: this.fetchImpl,
        timeoutMs: this.config.daemon.startupTimeoutMs,
        pollIntervalMs: this.pollIntervalMs,
      });
    } catch (error) {
      await stopProcess(proc, this.stopGraceMs);
      throw error;
    }

    this.activeProfileId = profile.id;
    this.activeSpec = spec;
    this.activeProcess = proc;

    // Clear active state if the child process dies unexpectedly later.
    void proc.exited.then(() => {
      if (this.activeProcess === proc) {
        this.activeProfileId = null;
        this.activeSpec = null;
        this.activeProcess = null;
      }
    });

    return spec;
  }

  async shutdown(): Promise<void> {
    if (this.startingPromise) {
      try {
        await this.startingPromise;
      } catch {
        // Ignore startup error during daemon teardown.
      }
    }

    const proc = this.activeProcess;
    this.activeProfileId = null;
    this.activeSpec = null;
    this.activeProcess = null;

    if (proc) {
      await stopProcess(proc, this.stopGraceMs);
    }
  }
}
