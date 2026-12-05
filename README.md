# T3 Local

[![CI](https://github.com/SeanDolan0/t3-local-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/SeanDolan0/t3-local-inference/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)
[![Runtime: Bun 1.4+](https://img.shields.io/badge/runtime-Bun_1.4%2B-14151a.svg)](https://bun.sh)
[![Platform: Linux](https://img.shields.io/badge/platform-Linux-4b5563.svg)](#requirements)

On-demand Inference Server lifecycle management and Agent Harness configuration sync for [T3 Code](https://t3.codes) on Linux.

`t3-local` replaces per-model launch scripts, manual VRAM swapping, and duplicated agent provider configs with one OpenAI-compatible Proxy Daemon on `127.0.0.1:11435` and a single YAML file of Launch Profiles.

[Setup with an agent](#setup-with-an-agent) · [Manual setup](#manual-setup) · [How it works](#how-it-works) · [CLI reference](#cli-reference) · [Configuration](#configuration) · [Development](#development)

## Setup with an agent

This repository includes [AGENTS.md](./AGENTS.md) and a step-by-step setup skill at [.agents/skills/t3-local-setup/SKILL.md](./.agents/skills/t3-local-setup/SKILL.md). Paste the prompt below into a coding agent such as T3 Code, Claude Code, Codex, Pi, or OpenCode to install, hardware-tune, sync, and verify `t3-local` on your machine:

```text
Set up t3-local on this machine from https://github.com/SeanDolan0/t3-local-inference.git.

1. If the repository is not cloned yet, clone it, run `bun install`, and run `bun run install-bin`. Confirm `t3-local` is on PATH.
2. Read and follow `.agents/skills/t3-local-setup/SKILL.md`.
3. Run `t3-local probe --json` to inspect my GPUs, VRAM, system RAM, CPU cores, Inference Servers, Agent Harnesses, and discovered Models.
4. Run `t3-local scan --json` to scaffold `~/.config/t3-local/config.yaml`, then tune each Launch Profile for my hardware and detected Thinking Levels.
5. Run `t3-local validate --json`, `t3-local setup --json`, and `t3-local status --json`.
6. Report the tuned Launch Profiles, synced Agent Harnesses, and `systemd --user` service status. Do not leave a Model loaded in VRAM unless I ask.
```

If you open an agent directly inside a cloned `t3-local-inference` directory, it can follow [.agents/skills/t3-local-setup/SKILL.md](./.agents/skills/t3-local-setup/SKILL.md) automatically.

## Requirements

- Linux with `systemd --user` for running the Proxy Daemon as a managed user service
- [Bun](https://bun.sh) 1.4 or newer
- One or both Inference Servers: `llama-server` from `llama.cpp` for GGUF Models, or TabbyAPI for EXL3 Models
- One or more supported Agent Harnesses: `pi`, `opencode`, or `omp`

## Manual setup

### 1. Install the CLI

Clone the repository, install dependencies, and compile the `t3-local` binary to `~/.local/bin/t3-local`:

```bash
git clone https://github.com/SeanDolan0/t3-local-inference.git
cd t3-local-inference
bun install
bun run install-bin
```

Ensure `~/.local/bin` is on your `PATH`. For local development without compiling, run commands with `bun run start <command>` or `bun link`.

### 2. Probe hardware and local Models

Inspect GPUs, available RAM, installed Inference Servers, Agent Harnesses, and Model metadata from `~/.local/share/models`:

```bash
t3-local probe --json
```

Pass `--models-dir <dir>` if your Models live outside `~/.local/share/models`.

### 3. Scan and tune Launch Profiles

Preview what `scan` detects, then scaffold `~/.config/t3-local/config.yaml` without overwriting existing Launch Profiles:

```bash
t3-local scan --dry-run
t3-local scan
```

Edit `~/.config/t3-local/config.yaml` to tune GPU offload, MoE cache sizing, context limits, and `thinking` levels for each Launch Profile, then validate the file:

```bash
t3-local validate
```

See [examples/config.example.yaml](./examples/config.example.yaml) for full GGUF and EXL3 Launch Profile examples, or run `t3-local config schema` to inspect every supported key.

### 4. Sync Agent Harnesses and enable the service

Run `setup` to scan, sync Agent Harnesses, enable local providers in T3 Code, and install the `systemd --user` unit in one pass:

```bash
t3-local setup
```

You can also run each step individually:

```bash
t3-local sync
t3-local doctor --fix
```

### 5. Use and inspect the active VRAM slot

Select any synced `t3-local` Model inside T3 Code. The Proxy Daemon cold-starts the matching Inference Server on the first request. Manage the active slot from any terminal:

```bash
t3-local status
t3-local load qwen4-gguf
t3-local pin
t3-local unload
```

## How it works

```text
T3 Code ──▶ Pi / OpenCode / Oh My Pi ──▶ t3-local Proxy Daemon (127.0.0.1:11435)
                                                │
                                ┌───────────────┴───────────────┐
                                ▼                               ▼
                          llama-server                      tabbyAPI
                         (GGUF, :11436)                  (EXL3, :11437)
```

- **Cold start by default.** `t3-local serve` binds `127.0.0.1:11435` with zero VRAM allocated and starts the target Inference Server on the first `POST /v1/chat/completions` request, unless `daemon.preloadModel` is configured.
- **Single active Inference Server.** Switching to another Launch Profile stops the running Inference Server with `SIGTERM`, waits `stopGraceMs` before sending `SIGKILL`, waits for process exit, and launches the target profile.
- **Active-turn FIFO queueing.** Requests for a different Model wait in a FIFO queue while SSE streams or completions are in flight, returning HTTP 503 if `queueTimeoutMs` expires.
- **Idle VRAM unloading.** An active Inference Server stops after 15 minutes of inactivity by default unless pinned in the Launch Profile with `pin: true` or at runtime with `t3-local pin`.
- **Thinking Level normalization.** `t3-local sync` maps each Launch Profile's `thinking` configuration into each Agent Harness's native schema, and the Proxy Daemon normalizes incoming `reasoning_effort` and `off` payloads to what the Model supports.
- **Non-destructive harness sync.** `t3-local sync` updates only the `t3-local` provider block inside Pi, OpenCode, and Oh My Pi configs, leaving existing providers, API keys, and settings untouched without patching T3 Code.

## CLI reference

| Command | Purpose | Key flags |
| --- | --- | --- |
| `t3-local serve` | Start the OpenAI-compatible HTTP and SSE Proxy Daemon | `--config`, `--host`, `--port` |
| `t3-local probe` | Inspect GPUs, RAM, CPU, servers, harnesses, and Model sizing clues | `--config`, `--models-dir`, `--json` |
| `t3-local scan` | Discover EXL3 and GGUF Models and scaffold missing Launch Profiles | `--config`, `--models-dir`, `--dry-run`, `--json` |
| `t3-local validate` | Validate `config.yaml` syntax, schema, and profile warnings | `--config`, `--json` |
| `t3-local config schema` | Print the JSON Schema for `config.yaml` | `--json` |
| `t3-local sync` | Merge `t3-local` provider capabilities into Agent Harness configs | `--config`, `--only`, `--dry-run`, `--json` |
| `t3-local setup` | Run `scan`, `sync`, and `doctor --fix` non-interactively | `--config`, `--models-dir`, `--only`, `--dry-run`, `--json` |
| `t3-local status` | Print slot state, active Model, pin state, and idle countdown | `--config`, `--url`, `--json` |
| `t3-local load <model>` | Warm or swap to a Launch Profile immediately | `--config`, `--url` |
| `t3-local unload` | Stop the active Inference Server after in-flight turns drain | `--config`, `--url` |
| `t3-local pin` | Prevent idle auto-unload for the active session | `--config`, `--url` |
| `t3-local unpin` | Re-enable idle auto-unload | `--config`, `--url` |
| `t3-local doctor` | Check config, server binaries, harnesses, T3 Code settings, and systemd | `--config`, `--fix`, `--json` |

## Configuration

`t3-local` resolves its YAML configuration from `$T3_LOCAL_CONFIG`, then `$XDG_CONFIG_HOME/t3-local/config.yaml`, then `~/.config/t3-local/config.yaml`.

### Daemon defaults

| Setting | Default | Description |
| --- | --- | --- |
| `daemon.host` | `127.0.0.1` | Loopback bind address for the Proxy Daemon |
| `daemon.port` | `11435` | Port for `/v1/*` OpenAI-compatible requests and control endpoints |
| `daemon.startupTimeoutMs` | `120000` | Maximum wait time for an Inference Server to pass its health check |
| `daemon.idleTimeoutMs` | `900000` | Idle unload timeout in milliseconds, or `0` to disable |
| `daemon.queueTimeoutMs` | `30000` | Maximum wait time in the model-swap queue before returning HTTP 503 |
| `daemon.stopGraceMs` | `5000` | Grace period after `SIGTERM` before escalating to `SIGKILL` |
| `daemon.preloadModel` | unset | Optional Launch Profile ID to warm at Proxy Daemon startup |

### Managed harness files

- **Pi.** `~/.pi/agent/models.json` under `providers.t3-local`
- **OpenCode.** `~/.config/opencode/opencode.json` under `provider.t3-local`
- **Oh My Pi.** `~/.omp/agent/models.yml` under `providers.t3-local`, synced automatically when the file exists or when `--only omp` is passed

T3 Code runs interactive Pi threads with extensions enabled, while launching `pi --no-extensions` for background tasks such as title generation and thread forks. Writing static capability blocks into `models.json` keeps both interactive and background T3 Code flows working without harness plugins.

<details>
<summary>Sample Launch Profile configuration</summary>

```yaml
modelsDir: ~/.local/share/models

profiles:
  qwen4-gguf:
    server: llama-server
    name: Qwen4 35B-A3B GGUF
    modelPath: ~/.local/share/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    contextWindow: 131072
    maxTokens: 32768
    reasoning: true
    toolCall: true
    gpuLayers: 999
    flashAttn: on
    parallel: 1
    threads: 12
    cpuMoe: true
    moeCacheMib: 5200
    jinja: true
    reasoningFormat: deepseek
    thinking:
      mode: effort
      efforts: [low, high, xhigh]
      defaultLevel: high
      effortMap:
        minimal: low
        medium: high
        max: xhigh
```

See [examples/config.example.yaml](./examples/config.example.yaml) for a full configuration covering both `llama-server` and `tabby-api`.

</details>

## Development

```bash
bun run typecheck
bun test
bun run build
```

All tests run without loading local Models onto a GPU by injecting stub HTTP Inference Servers behind `ServerSpawner` and temporary directories behind filesystem path resolvers.

- [GLOSSARY.md](./GLOSSARY.md) defines canonical domain terminology.
- [docs/adr](./docs/adr) records architectural decisions for proxy behavior, VRAM guarantees, harness sync, and Thinking Level normalization.
- [CONTRIBUTING.md](./CONTRIBUTING.md) covers contribution expectations and test seams.

## License

[MIT](./LICENSE)
