import type { LaunchProfile, T3LocalConfig } from "../config.ts";
import type { InferenceServerAdapter, LaunchSpec } from "./inference-server.ts";

type FlagValue = string | number | undefined;

function appendFlag(args: string[], flag: string, value: FlagValue): void {
  if (value !== undefined) {
    args.push(flag, String(value));
  }
}

/**
 * Inference Server adapter for llama.cpp's llama-server binary.
 */
export const llamaServerAdapter: InferenceServerAdapter = {
  buildLaunchSpec(profile: LaunchProfile, config: T3LocalConfig): LaunchSpec {
    const serverCfg = config.servers.llamaServer;
    if (!profile.modelPath) {
      throw new Error(
        `Launch Profile '${profile.id}' requires modelPath for llama-server`,
      );
    }
    const args: string[] = [
      serverCfg.binaryPath,
      "-m",
      profile.modelPath,
      "--host",
      serverCfg.host,
      "--port",
      String(serverCfg.port),
      "--alias",
      profile.alias ?? profile.id,
    ];

    const valueFlags: Array<[string, FlagValue]> = [
      ["-ngl", profile.gpuLayers],
      ["-fa", profile.flashAttn],
      ["-c", profile.contextWindow],
      ["-np", profile.parallel],
      ["-t", profile.threads],
      ["--moe-cache-mib", profile.moeCacheMib],
      ["--moe-cache-cpu-share", profile.moeCacheCpuShare],
      ["--load-mode", profile.loadMode],
      ["--lazy-mode", profile.lazyMode],
      ["--cache-ram", profile.cacheRam],
      ["--reasoning-format", profile.reasoningFormat],
      ["--reasoning", profile.reasoningMode],
      ["--reasoning-budget", profile.reasoningBudget],
      ["--temp", profile.temperature],
      ["--top-p", profile.topP],
      ["--top-k", profile.topK],
      ["--min-p", profile.minP],
    ];

    for (const [flag, value] of valueFlags) {
      appendFlag(args, flag, value);
    }

    if (profile.cpuMoe) args.push("-cmoe");
    if (profile.jinja) args.push("--jinja");

    for (const tensorOverride of profile.overrideTensors ?? []) {
      args.push("-ot", tensorOverride);
    }

    if (profile.extraArgs) {
      args.push(...profile.extraArgs);
    }

    const baseUrl = `http://${serverCfg.host}:${serverCfg.port}`;
    return {
      command: args,
      baseUrl,
      healthUrl: `${baseUrl}/health`,
    };
  },

  async isReady(response: Response): Promise<boolean> {
    return response.ok;
  },
};
