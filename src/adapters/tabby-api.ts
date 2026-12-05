import {
  TABBY_API_DEFAULTS,
  type LaunchProfile,
  type T3LocalConfig,
} from "../config.ts";
import type { InferenceServerAdapter, LaunchSpec } from "./inference-server.ts";

type FlagValue = string | number | boolean | undefined;

function appendFlag(args: string[], flag: string, value: FlagValue): void {
  if (value !== undefined) {
    args.push(flag, String(value));
  }
}

function appendNumberList(
  args: string[],
  flag: string,
  values: number[] | undefined,
): void {
  if (values !== undefined && values.length > 0) {
    args.push(flag, ...values.map(String));
  }
}

/**
 * Inference Server adapter for TabbyAPI running inside an EXL3 virtual environment.
 *
 * TabbyAPI exposes its Pydantic config fields as kebab-case CLI flags. Boolean
 * fields are passed as explicit `true`/`false` values because TabbyAPI's
 * argparse setup does not use `store_true` flags.
 */
export const tabbyApiAdapter: InferenceServerAdapter = {
  buildLaunchSpec(profile: LaunchProfile, config: T3LocalConfig): LaunchSpec {
    const serverCfg = config.servers.tabbyApi ?? TABBY_API_DEFAULTS;
    const modelName = profile.modelName ?? profile.modelPath;
    if (!modelName) {
      throw new Error(
        `Launch Profile '${profile.id}' requires modelName or modelPath for tabby-api`,
      );
    }

    const args: string[] = [
      serverCfg.pythonPath,
      serverCfg.entryScript,
      "--host",
      serverCfg.host,
      "--port",
      String(serverCfg.port),
    ];

    args.push("--model-name", modelName);
    appendFlag(args, "--model-dir", profile.modelDir ?? serverCfg.modelDir);
    appendFlag(args, "--backend", profile.backend);
    appendFlag(args, "--max-seq-len", profile.maxSeqLen);
    appendFlag(args, "--cache-size", profile.cacheSize);
    appendFlag(args, "--cache-mode", profile.cacheMode);
    appendFlag(args, "--max-batch-size", profile.maxBatchSize);
    appendFlag(args, "--gpu-split-auto", profile.gpuSplitAuto);
    appendNumberList(args, "--autosplit-reserve", profile.autosplitReserve);
    appendFlag(args, "--cpu-moe-split-experts", profile.cpuMoeSplitExperts);
    appendFlag(args, "--cpu-moe-threads", profile.cpuMoeThreads);
    appendFlag(args, "--cpu-moe-pinned-arena", profile.cpuMoePinnedArena);
    appendFlag(args, "--ngram-ram", profile.ngramRam);
    appendFlag(args, "--chunk-size", profile.chunkSize);
    appendFlag(args, "--output-chunking", profile.outputChunking);
    appendFlag(args, "--warmup", profile.warmup);
    appendFlag(args, "--reasoning", profile.reasoning);
    appendFlag(args, "--tool-format", profile.toolFormat);
    appendFlag(args, "--disable-auth", profile.disableAuth);

    if (profile.extraArgs) {
      args.push(...profile.extraArgs);
    }

    const baseUrl = `http://${serverCfg.host}:${serverCfg.port}`;
    return {
      command: args,
      cwd: serverCfg.workingDir,
      baseUrl,
      // TabbyAPI returns 503/404 here until the model container finishes loading.
      healthUrl: `${baseUrl}/v1/model`,
    };
  },

  async isReady(response: Response): Promise<boolean> {
    return response.ok;
  },
};
