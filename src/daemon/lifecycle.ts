import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import {
  defaultServerSpawner,
  getInferenceServerAdapter,
  type InferenceServerAdapter,
  type LaunchSpec,
  type ServerProcess,
  type ServerSpawner,
} from "../adapters/inference-server.ts";

export type SlotState = "cold" | "starting" | "ready" | "stopping" | "unhealthy";

export interface SlotLease {
  readonly profileId: string;
  readonly spec: LaunchSpec;
  release(): void;
}

export interface SlotStatus {
  state: SlotState;
  activeProfile: string | null;
  targetProfile: string | null;
  inFlight: number;
  queuedCount: number;
  pinned: boolean;
  runtimePinned: boolean;
  idleTimeoutMs: number;
  /** Milliseconds until the idle auto-unload fires, or null when no timer is scheduled. */
  idleRemainingMs: number | null;
  lastActivityAt: number | null;
}

export interface SlotCoordinatorOptions {
  config: T3LocalConfig;
  spawner?: ServerSpawner;
  fetchImpl?: typeof fetch;
  pollIntervalMs?: number;
  stopGraceMs?: number;
  idleTimeoutMs?: number;
  queueTimeoutMs?: number;
}

/** Raised when launching or reaching readiness on an Inference Server fails. */
export class InferenceStartupError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InferenceStartupError";
  }
}

/** Raised when waiting in the swap queue exceeds queueTimeoutMs. */
export class SwapQueueTimeoutError extends Error {
  readonly profileId: string;
  readonly timeoutMs: number;

  constructor(profileId: string, timeoutMs: number) {
    super(
      `Timed out after ${timeoutMs}ms waiting in swap queue for '${profileId}'`,
    );
    this.name = "SwapQueueTimeoutError";
    this.profileId = profileId;
    this.timeoutMs = timeoutMs;
  }
}

type SlotAcquirer =
  | {
      kind: "acquire";
      resolve: (lease: SlotLease) => void;
      reject: (error: unknown) => void;
    }
  | {
      kind: "load";
      resolve: (spec: LaunchSpec) => void;
      reject: (error: unknown) => void;
    };

type Waiter =
  | {
      kind: "acquire";
      profile: LaunchProfile;
      resolve: (lease: SlotLease) => void;
      reject: (error: unknown) => void;
      timer: ReturnType<typeof setTimeout> | null;
      settled: boolean;
    }
  | {
      kind: "load";
      profile: LaunchProfile;
      resolve: (spec: LaunchSpec) => void;
      reject: (error: unknown) => void;
      timer: ReturnType<typeof setTimeout> | null;
      settled: boolean;
    }
  | {
      kind: "unload";
      resolve: () => void;
      reject: (error: unknown) => void;
      timer: ReturnType<typeof setTimeout> | null;
      settled: boolean;
    };

interface TransitionState {
  kind: "starting" | "stopping";
  targetProfile: LaunchProfile | null;
  acquirers: SlotAcquirer[];
  abortController: AbortController;
  promise: Promise<void>;
}

async function stopProcess(proc: ServerProcess, graceMs: number): Promise<void> {
  proc.kill("SIGTERM");
  let timer: ReturnType<typeof setTimeout> | null = null;
  const exitedCleanly = await Promise.race([
    proc.exited.then(() => true),
    new Promise<boolean>((resolve) => {
      timer = setTimeout(() => resolve(false), graceMs);
    }),
  ]);
  if (timer !== null) {
    clearTimeout(timer);
  }
  if (!exitedCleanly) {
    proc.kill("SIGKILL");
    await proc.exited;
  }
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0 || signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

async function waitForServerReady(params: {
  spec: LaunchSpec;
  proc: ServerProcess;
  adapter: InferenceServerAdapter;
  fetchImpl: typeof fetch;
  timeoutMs: number;
  pollIntervalMs: number;
  signal?: AbortSignal;
}): Promise<void> {
  const deadline = Date.now() + params.timeoutMs;
  let earlyExitCode: number | undefined;
  let exited = false;

  void params.proc.exited.then((code) => {
    exited = true;
    earlyExitCode = code;
  });

  while (Date.now() < deadline) {
    if (params.signal?.aborted) {
      throw new InferenceStartupError("Inference Server startup aborted");
    }

    if (exited) {
      throw new InferenceStartupError(
        `Inference Server exited before readiness with code ${earlyExitCode ?? "unknown"}`,
      );
    }

    try {
      const response = await params.fetchImpl(params.spec.healthUrl, {
        signal: params.signal,
      });
      if (await params.adapter.isReady(response)) {
        if (params.signal?.aborted) {
          throw new InferenceStartupError("Inference Server startup aborted");
        }
        return;
      }
    } catch (error) {
      if (params.signal?.aborted) {
        throw error instanceof InferenceStartupError
          ? error
          : new InferenceStartupError("Inference Server startup aborted");
      }
      // Connection refused is expected until the child process binds its port.
    }

    if (params.signal?.aborted) {
      throw new InferenceStartupError("Inference Server startup aborted");
    }

    const remainingMs = deadline - Date.now();
    if (remainingMs <= 0) break;
    await sleepWithAbort(
      Math.min(params.pollIntervalMs, remainingMs),
      params.signal,
    );
  }

  throw new InferenceStartupError(
    `Inference Server did not become ready within ${params.timeoutMs}ms`,
  );
}

/**
 * Coordinates single-slot launching, swapping, queueing, idle unloading, and shutdown
 * for the active Inference Server.
 */
export class SlotCoordinator {
  private readonly config: T3LocalConfig;
  private readonly spawner: ServerSpawner;
  private readonly fetchImpl: typeof fetch;
  private readonly pollIntervalMs: number;
  private readonly stopGraceMs: number;
  private readonly idleTimeoutMs: number;
  private readonly queueTimeoutMs: number;

  private activeProfile: LaunchProfile | null = null;
  private activeSpec: LaunchSpec | null = null;
  private activeProcess: ServerProcess | null = null;
  private inFlight = 0;
  private runtimePinned = false;
  private idleTimer: ReturnType<typeof setTimeout> | null = null;
  private idleDeadline: number | null = null;
  private lastActivityAt: number | null = null;
  private unhealthy = false;
  private shuttingDown = false;
  private transition: TransitionState | null = null;
  private readonly waitQueue: Waiter[] = [];

  constructor(options: SlotCoordinatorOptions) {
    this.config = options.config;
    this.spawner = options.spawner ?? defaultServerSpawner;
    this.fetchImpl = options.fetchImpl ?? fetch;
    this.pollIntervalMs = options.pollIntervalMs ?? 100;
    this.stopGraceMs = options.stopGraceMs ?? options.config.daemon.stopGraceMs;
    this.idleTimeoutMs =
      options.idleTimeoutMs ?? options.config.daemon.idleTimeoutMs;
    this.queueTimeoutMs =
      options.queueTimeoutMs ?? options.config.daemon.queueTimeoutMs;
  }

  get state(): SlotState {
    if (this.transition) return this.transition.kind;
    if (this.unhealthy) return "unhealthy";
    if (this.activeSpec) return "ready";
    return "cold";
  }

  get currentProfileId(): string | null {
    return this.activeProfile?.id ?? null;
  }

  private isPinned(): boolean {
    return this.runtimePinned || Boolean(this.activeProfile?.pin);
  }

  getStatus(): SlotStatus {
    return {
      state: this.state,
      activeProfile: this.activeProfile?.id ?? null,
      targetProfile: this.transition?.targetProfile?.id ?? null,
      inFlight: this.inFlight,
      queuedCount: this.waitQueue.length,
      pinned: this.isPinned(),
      runtimePinned: this.runtimePinned,
      idleTimeoutMs: this.idleTimeoutMs,
      idleRemainingMs:
        this.idleDeadline === null
          ? null
          : Math.max(0, this.idleDeadline - Date.now()),
      lastActivityAt: this.lastActivityAt,
    };
  }

  /**
   * Acquires an in-flight lease for the given Launch Profile, starting or swapping
   * the active Inference Server if needed (waiting in FIFO order while busy).
   */
  acquire(profile: LaunchProfile): Promise<SlotLease> {
    return this.requestSlot("acquire", profile) as Promise<SlotLease>;
  }

  /**
   * Loads the given Launch Profile into the slot without holding an in-flight lease.
   */
  load(profile: LaunchProfile): Promise<LaunchSpec> {
    return this.requestSlot("load", profile) as Promise<LaunchSpec>;
  }

  /**
   * Unloads the active Inference Server once any in-flight requests drain.
   */
  unload(): Promise<void> {
    if (this.shuttingDown) {
      return Promise.resolve();
    }

    if (
      !this.transition &&
      this.waitQueue.length === 0 &&
      this.inFlight === 0 &&
      !this.activeProcess
    ) {
      this.unhealthy = false;
      this.clearIdleTimer();
      return Promise.resolve();
    }

    if (
      !this.transition &&
      this.waitQueue.length === 0 &&
      this.inFlight === 0 &&
      this.activeProcess
    ) {
      return this.startUnloadTransition();
    }

    return new Promise<void>((resolve, reject) => {
      const waiter: Waiter = {
        kind: "unload",
        resolve,
        reject,
        timer: null,
        settled: false,
      };
      this.enqueueWaiter(waiter, "unload");
    });
  }

  /**
   * Sets or clears the runtime pin override that prevents idle auto-unloading.
   */
  setPinned(pinned: boolean): void {
    this.runtimePinned = pinned;
    if (pinned) {
      this.clearIdleTimer();
    } else {
      this.scheduleIdleTimerIfNeeded();
    }
  }

  private requestSlot(
    kind: "acquire" | "load",
    profile: LaunchProfile,
  ): Promise<SlotLease | LaunchSpec> {
    if (this.shuttingDown) {
      return Promise.reject(
        new InferenceStartupError("SlotCoordinator is shutting down"),
      );
    }

    if (
      !this.transition &&
      this.waitQueue.length === 0 &&
      this.activeProfile?.id === profile.id &&
      this.activeSpec
    ) {
      this.clearIdleTimer();
      this.lastActivityAt = Date.now();
      if (kind === "acquire") {
        return Promise.resolve(
          this.createLease(this.activeProfile.id, this.activeSpec),
        );
      }
      return Promise.resolve(this.activeSpec);
    }

    if (
      this.transition &&
      this.waitQueue.length === 0 &&
      this.transition.targetProfile?.id === profile.id
    ) {
      return new Promise((resolve, reject) => {
        if (kind === "acquire") {
          this.transition!.acquirers.push({ kind: "acquire", resolve, reject });
        } else {
          this.transition!.acquirers.push({ kind: "load", resolve, reject });
        }
      });
    }

    if (!this.transition && this.waitQueue.length === 0 && this.inFlight === 0) {
      return new Promise((resolve, reject) => {
        const acquirer: SlotAcquirer =
          kind === "acquire"
            ? { kind: "acquire", resolve, reject }
            : { kind: "load", resolve, reject };
        this.startSwapTransition(profile, [acquirer]);
      });
    }

    return new Promise((resolve, reject) => {
      const waiter: Waiter =
        kind === "acquire"
          ? {
              kind: "acquire",
              profile,
              resolve,
              reject,
              timer: null,
              settled: false,
            }
          : {
              kind: "load",
              profile,
              resolve,
              reject,
              timer: null,
              settled: false,
            };
      this.enqueueWaiter(waiter, profile.id);
    });
  }

  private enqueueWaiter(waiter: Waiter, label: string): void {
    waiter.timer = setTimeout(() => {
      if (waiter.settled) return;
      waiter.settled = true;
      const idx = this.waitQueue.indexOf(waiter);
      if (idx !== -1) {
        this.waitQueue.splice(idx, 1);
      }
      waiter.reject(new SwapQueueTimeoutError(label, this.queueTimeoutMs));
      this.processQueue();
    }, this.queueTimeoutMs);

    this.waitQueue.push(waiter);
  }

  private clearWaiterTimer(waiter: Waiter): void {
    if (waiter.timer !== null) {
      clearTimeout(waiter.timer);
      waiter.timer = null;
    }
  }

  private createLease(profileId: string, spec: LaunchSpec): SlotLease {
    this.inFlight += 1;
    this.lastActivityAt = Date.now();
    let released = false;
    return {
      profileId,
      spec,
      release: () => {
        if (released) return;
        released = true;
        this.lastActivityAt = Date.now();
        if (this.inFlight > 0) {
          this.inFlight -= 1;
        }
        if (this.inFlight === 0 && !this.shuttingDown) {
          this.processQueue();
          this.scheduleIdleTimerIfNeeded();
        }
      },
    };
  }

  private clearIdleTimer(): void {
    if (this.idleTimer !== null) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
    this.idleDeadline = null;
  }

  private canScheduleIdleUnload(): boolean {
    return (
      !this.shuttingDown &&
      this.inFlight === 0 &&
      !this.isPinned() &&
      this.idleTimeoutMs > 0 &&
      this.transition === null &&
      this.waitQueue.length === 0 &&
      this.activeProcess !== null
    );
  }

  private scheduleIdleTimerIfNeeded(): void {
    if (!this.canScheduleIdleUnload() || this.idleTimer !== null) {
      return;
    }

    this.idleDeadline = Date.now() + this.idleTimeoutMs;
    this.idleTimer = setTimeout(() => {
      this.idleTimer = null;
      this.idleDeadline = null;
      if (!this.canScheduleIdleUnload()) {
        return;
      }
      void this.startUnloadTransition().catch(() => {});
    }, this.idleTimeoutMs);
  }

  private processQueue(): void {
    if (this.shuttingDown || this.transition !== null) {
      return;
    }

    // Drain any contiguous head waiters whose target is already loaded and ready.
    while (
      this.waitQueue.length > 0 &&
      this.waitQueue[0]!.kind !== "unload" &&
      this.activeProfile?.id === this.waitQueue[0]!.profile.id &&
      this.activeSpec !== null
    ) {
      const next = this.waitQueue.shift()!;
      if (next.kind === "unload") break;
      this.clearWaiterTimer(next);
      next.settled = true;
      this.clearIdleTimer();
      if (next.kind === "acquire") {
        next.resolve(this.createLease(this.activeProfile.id, this.activeSpec));
      } else {
        next.resolve(this.activeSpec);
      }
    }

    if (this.waitQueue.length === 0) {
      this.scheduleIdleTimerIfNeeded();
      return;
    }

    // Different-model swaps and explicit unloads wait until active requests drain.
    if (this.inFlight > 0) {
      return;
    }

    const head = this.waitQueue.shift()!;
    this.clearWaiterTimer(head);
    head.settled = true;

    if (head.kind === "unload") {
      this.startUnloadTransition().then(head.resolve, head.reject);
      return;
    }

    const targetProfile = head.profile;
    const acquirers: SlotAcquirer[] = [
      head.kind === "acquire"
        ? { kind: "acquire", resolve: head.resolve, reject: head.reject }
        : { kind: "load", resolve: head.resolve, reject: head.reject },
    ];

    // Coalesce contiguous waiters targeting the exact same profile.
    while (
      this.waitQueue.length > 0 &&
      this.waitQueue[0]!.kind !== "unload" &&
      this.waitQueue[0]!.profile.id === targetProfile.id
    ) {
      const sibling = this.waitQueue.shift()!;
      if (sibling.kind === "unload") break;
      this.clearWaiterTimer(sibling);
      sibling.settled = true;
      acquirers.push(
        sibling.kind === "acquire"
          ? { kind: "acquire", resolve: sibling.resolve, reject: sibling.reject }
          : { kind: "load", resolve: sibling.resolve, reject: sibling.reject },
      );
    }

    this.startSwapTransition(targetProfile, acquirers);
  }

  private startUnloadTransition(): Promise<void> {
    this.clearIdleTimer();
    const proc = this.activeProcess;
    this.activeProfile = null;
    this.activeSpec = null;
    this.activeProcess = null;

    if (!proc) {
      return Promise.resolve();
    }

    const abortController = new AbortController();
    const promise = (async () => {
      try {
        await stopProcess(proc, this.stopGraceMs);
      } finally {
        this.transition = null;
        this.processQueue();
      }
    })();

    this.transition = {
      kind: "stopping",
      targetProfile: null,
      acquirers: [],
      abortController,
      promise,
    };

    return promise;
  }

  private startSwapTransition(
    profile: LaunchProfile,
    initialAcquirers: SlotAcquirer[],
  ): void {
    this.clearIdleTimer();
    this.unhealthy = false;
    const abortController = new AbortController();
    const transition: TransitionState = {
      kind: this.activeProcess ? "stopping" : "starting",
      targetProfile: profile,
      acquirers: [...initialAcquirers],
      abortController,
      promise: Promise.resolve(),
    };
    this.transition = transition;

    transition.promise = (async () => {
      try {
        const previousProc = this.activeProcess;
        this.activeProfile = null;
        this.activeSpec = null;
        this.activeProcess = null;

        if (previousProc) {
          transition.kind = "stopping";
          await stopProcess(previousProc, this.stopGraceMs);
        }

        if (this.shuttingDown || abortController.signal.aborted) {
          throw new InferenceStartupError("SlotCoordinator is shutting down");
        }

        transition.kind = "starting";
        const { spec, proc } = await this.launchCold(
          profile,
          abortController.signal,
        );

        this.activeProfile = profile;
        this.activeSpec = spec;
        this.activeProcess = proc;
        this.unhealthy = false;
        this.lastActivityAt = Date.now();

        // Mark unhealthy if the active Inference Server process exits unexpectedly.
        void proc.exited.then(() => {
          if (this.activeProcess === proc) {
            this.activeProfile = null;
            this.activeSpec = null;
            this.activeProcess = null;
            this.unhealthy = !this.shuttingDown;
            this.clearIdleTimer();
            if (!this.transition && !this.shuttingDown) {
              this.processQueue();
            }
          }
        });

        this.transition = null;

        // Grant leases synchronously before pumping waitQueue so inFlight > 0
        // prevents queued different-model swaps from preempting active callers.
        for (const acquirer of transition.acquirers) {
          if (acquirer.kind === "acquire") {
            acquirer.resolve(this.createLease(profile.id, spec));
          } else {
            acquirer.resolve(spec);
          }
        }
      } catch (error) {
        this.transition = null;
        this.unhealthy = !this.shuttingDown;
        for (const acquirer of transition.acquirers) {
          acquirer.reject(error);
        }
      } finally {
        if (!this.shuttingDown) {
          this.processQueue();
          this.scheduleIdleTimerIfNeeded();
        }
      }
    })();
  }

  private async launchCold(
    profile: LaunchProfile,
    signal: AbortSignal,
  ): Promise<{ spec: LaunchSpec; proc: ServerProcess }> {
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
        signal,
      });
    } catch (error) {
      await stopProcess(proc, this.stopGraceMs);
      throw error;
    }

    return { spec, proc };
  }

  /**
   * Cancels pending timers, rejects queued waiters, aborts active startup,
   * and stops any running Inference Server.
   */
  async shutdown(): Promise<void> {
    this.shuttingDown = true;
    this.clearIdleTimer();

    while (this.waitQueue.length > 0) {
      const waiter = this.waitQueue.shift()!;
      this.clearWaiterTimer(waiter);
      if (!waiter.settled) {
        waiter.settled = true;
        waiter.reject(
          new InferenceStartupError("SlotCoordinator is shutting down"),
        );
      }
    }

    if (this.transition) {
      this.transition.abortController.abort();
      try {
        await this.transition.promise;
      } catch {
        // Ignore transition errors during daemon teardown.
      }
    }

    const proc = this.activeProcess;
    this.activeProfile = null;
    this.activeSpec = null;
    this.activeProcess = null;

    if (proc) {
      await stopProcess(proc, this.stopGraceMs);
    }
  }
}
