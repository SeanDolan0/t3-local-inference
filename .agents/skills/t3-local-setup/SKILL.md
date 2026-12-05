---
name: t3-local-setup
description: Install, configure, hardware-tune, sync, and verify t3-local for local Inference Servers and T3 Code Agent Harnesses. Use when asked to set up, configure, or troubleshoot t3-local on a machine.
---

# T3 Local Setup

Follow this non-interactive workflow to install `t3-local`, probe hardware and discovered Models, tune Launch Profiles in `~/.config/t3-local/config.yaml`, sync Agent Harnesses, and verify `systemd --user`.

## 1. Install the binary

From the repository root:

```bash
bun install
bun run install-bin
```

Confirm `~/.local/bin` is on `PATH` (`which t3-local`).

## 2. Probe hardware, runtimes, and models

Run the read-only probe before writing or editing `config.yaml`:

```bash
t3-local probe --json
```

Use the JSON output to read:
- `hardware.gpus`: GPU names, total VRAM (`vramTotalMib`), and free VRAM (`vramFreeMib`).
- `hardware.ram` and `hardware.cpu`: system memory (`availableBytes`) and CPU thread count.
- `inferenceServers`: whether `llama-server` and `tabbyApi` (`pythonPath`, `workingDir`, `entryScriptPath`) are available.
- `harnesses`: which Agent Harnesses (`pi`, `opencode`, `omp`) are installed and whether T3 Code `settings.json` enables them.
- `models`: discovered GGUF and EXL3 Models with `totalBytes`, `layerCount`, `expertCount`, `activeExpertCount`, `bitsPerWeight`, `contextWindow`, and `templateThinkingHints`.

## 3. Scaffold `config.yaml`

Run `scan` to create `~/.config/t3-local/config.yaml` or add missing Launch Profiles without overwriting existing entries:

```bash
t3-local scan --json
```

Pass `--models-dir <dir>` if models live outside `~/.local/share/models`. Inspect the full config schema at any time with:

```bash
t3-local config schema --json
```

## 4. Tune Launch Profiles in `config.yaml`

Edit `~/.config/t3-local/config.yaml` directly using the facts from `probe --json`:

### `llama-server` (GGUF)
- **Full GPU fit** (`model.totalBytes` plus 2 to 4 GiB KV headroom fits in `vramTotalMib`): set `gpuLayers: 999`, `flashAttn: on`, `parallel: 1`.
- **MoE larger than VRAM** (`expertCount > 0` and `totalBytes > vramTotalMib`): set `gpuLayers: 999`, `cpuMoe: true`, `loadMode: mmap`, `lazyMode: on`, `overrideTensors: ["per_layer_token_embd=CPU"]`, and size `moeCacheMib` to fit the remaining VRAM after dense layers and KV cache (around 40 to 45% of VRAM on 12 GiB cards for 35B MoE models), with `moeCacheCpuShare: 0`.
- **Threads**: set `threads` to physical/performance core count (often half of logical threads, typically 8 to 12).
- **Reasoning**: when `model.reasoning` is true, set `jinja: true` and `reasoningFormat: deepseek`.

### `tabby-api` (EXL3)
- Configure `servers.tabbyApi` (`pythonPath`, `workingDir`, `entryScript`, optional `modelDir`) when using a custom location.
- Set `backend: exllamav3`, `maxSeqLen` and `cacheSize` to the target context window, `cacheMode: Q8` (drop to `Q6` or `Q4` if VRAM is tight), `gpuSplitAuto: true`, `autosplitReserve: [96]`, `warmup: true`, `toolFormat: auto`, `disableAuth: true`.
- **MoE CPU split**: when weights exceed VRAM, set `cpuMoeSplitExperts` to keep cold experts in system RAM (leaving hot experts in VRAM within budget), `cpuMoeThreads`, and `cpuMoePinnedArena: true`.

### Thinking Levels (`thinking` and `compat`)
- Use `templateThinkingHints.detectedEfforts` from `probe --json` (or inspect `chat_template.jinja`) to configure `thinking.efforts` and `thinking.defaultLevel`.
- Example for Qwen4 (accepts `off`, `low`, `high`, `xhigh`; rejects `medium`):
  ```yaml
  thinking:
    mode: effort
    efforts: [low, high, xhigh]
    defaultLevel: high
    effortMap:
      minimal: low
      medium: high
      max: xhigh
  compat:
    supportsDeveloperRole: false
    supportsUsageInStreaming: true
    supportsReasoningEffort: true
    reasoningContentField: reasoning_content
  ```
- For templates that disable thinking via `enable_thinking: false` instead of `reasoning_effort: "off"`, set `thinking.offMode: chat_template_kwargs` (for `llama-server`) or `thinking.offMode: enable_thinking` (for `tabby-api`) and include `off` in `thinking.efforts`.

## 5. Validate, sync, and start the service

Validate `config.yaml` before touching harness configs:

```bash
t3-local validate --json
```

Then run idempotent setup (or `sync` and `doctor --fix` separately):

```bash
t3-local setup --json
```

Or run step by step:

```bash
t3-local sync --json
t3-local doctor --fix --json
```

Confirm exit code `0` and `status --json` reports the Proxy Daemon reachable:

```bash
t3-local status --json
```

Only run `t3-local load <profile>` if the user wants a Model warmed into VRAM immediately.
