import type { InferenceServerKind, LaunchProfile, T3LocalConfig } from "../config.ts";
import { llamaServerAdapter } from "./llama-server.ts";
import { tabbyApiAdapter } from "./tabby-api.ts";

export interface LaunchSpec {
  command: string[];
  cwd?: string;
  env?: Record<string, string>;
  baseUrl: string;
  healthUrl: string;
}

export interface InferenceServerAdapter {
  buildLaunchSpec(profile: LaunchProfile, config: T3LocalConfig): LaunchSpec;
  isReady(response: Response): Promise<boolean>;
}

export interface ServerProcess {
  readonly pid: number;
  readonly exited: Promise<number>;
  kill(signal?: number | NodeJS.Signals): void;
}

export type ServerSpawner = (spec: LaunchSpec) => ServerProcess;

/**
 * Default process spawner backed by Bun.spawn for production Inference Servers.
 */
export const defaultServerSpawner: ServerSpawner = (spec) => {
  const proc = Bun.spawn(spec.command, {
    cwd: spec.cwd,
    env: spec.env ? { ...process.env, ...spec.env } : process.env,
    stdout: "inherit",
    stderr: "inherit",
  });

  return {
    pid: proc.pid,
    exited: proc.exited,
    kill(signal) {
      proc.kill(signal);
    },
  };
};

const ADAPTERS: Record<InferenceServerKind, InferenceServerAdapter> = {
  "llama-server": llamaServerAdapter,
  "tabby-api": tabbyApiAdapter,
};

/**
 * Resolves the Inference Server adapter for a Launch Profile server kind.
 */
export function getInferenceServerAdapter(
  kind: InferenceServerKind,
): InferenceServerAdapter {
  return ADAPTERS[kind];
}
