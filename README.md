# T3 Local

`t3-local` manages local Inference Server lifecycles and Agent Harness configuration for [T3 Code](https://t3.codes) on Linux.

Instead of keeping separate launch scripts for `llama-server` and TabbyAPI, swapping models by hand to fit VRAM, and duplicating model definitions across agent configs, `t3-local` runs one OpenAI-compatible Proxy Daemon on `127.0.0.1:11435` and syncs static capability blocks into Pi, OpenCode, and Oh My Pi.

## How it works

```
T3 Code ─▶ Pi / OpenCode / Oh My Pi ─▶ t3-local Proxy Daemon (127.0.0.1:11435)
                                              │
                              ┌───────────────┴───────────────┐
                              ▼                               ▼
                        llama-server                      tabbyAPI
                        (GGUF, :11436)                  (EXL3, :11437)
```

- **Cold start by default**: `t3-local serve` binds `127.0.0.1:11435` with zero VRAM occupied and wakes the matching Inference Server on the first `POST /v1/chat/completions` request, unless `daemon.preloadModel` is set.
- **Single active Inference Server**: Switching models stops the active server with `SIGTERM`, escalates to `SIGKILL` after `stopGraceMs`, waits for process exit, and launches the target Launch Profile.
- **Active-turn FIFO queueing**: Incoming requests targeting a different Model wait in a FIFO queue while SSE streams or completions are in flight, returning HTTP 503 if `queueTimeoutMs` expires.
- **Idle VRAM unloading**: An active Inference Server stops automatically after 15 minutes of inactivity by default, unless pinned via Launch Profile `pin: true` or `t3-local pin`.
- **Non-destructive harness sync**: `t3-local sync` merges only a `t3-local` provider block into Pi's `models.json`, OpenCode's `opencode.json`, and Oh My Pi's `models.yml`, leaving existing providers, API keys, and settings untouched.
- **External T3 Code boundary**: Integration uses T3 Code's existing provider settings and Agent Harness files without patching T3 Code.

## Requirements

- Linux with `systemd --user` if running as a background service
- [Bun](https://bun.sh) 1.4 or newer
- One or both Inference Servers: `llama-server` from `llama.cpp` for GGUF weights, or TabbyAPI for EXL3 weights
- One or more supported Agent Harnesses: `pi`, `opencode`, or `omp`

## Installation

Clone the repository, install dependencies, and either compile a standalone binary or link the CLI with Bun.

```bash
git clone https://github.com/SeanDolan0/t3-local-inference.git
cd t3-local-inference
bun install
bun run build
install -Dm755 dist/t3-local ~/.local/bin/t3-local
```

For development without compiling, run commands directly with `bun run start <command>` or `bun link`.

## Quick start

1. Scan your local models folder to scaffold `~/.config/t3-local/config.yaml` from EXL3 `config.json` files and GGUF binary headers:

```bash
t3-local scan --dry-run
t3-local scan
```

2. Review `~/.config/t3-local/config.yaml` and tune GPU offload, MoE cache, or context flags for each Launch Profile. See [examples/config.example.yaml](./examples/config.example.yaml) for a complete example.

3. Sync your Launch Profiles into Pi and OpenCode:

```bash
t3-local sync
```

4. Check executables, T3 Code provider settings, and the `systemd --user` unit, then apply repairs when ready:

```bash
t3-local doctor
t3-local doctor --fix
```

5. Start using local models inside T3 Code. You can inspect or control the active VRAM slot from any terminal:

```bash
t3-local status
t3-local load qwen4-35b-a3b
t3-local pin
t3-local unload
```

## CLI reference

| Command | Purpose | Key flags |
| --- | --- | --- |
| `t3-local serve` | Start the OpenAI-compatible HTTP and SSE Proxy Daemon | `--config`, `--host`, `--port` |
| `t3-local scan` | Discover EXL3 and GGUF models and scaffold missing Launch Profiles | `--config`, `--models-dir`, `--dry-run` |
| `t3-local sync` | Merge `t3-local` provider capabilities into Agent Harness configs | `--config`, `--only`, `--dry-run` |
| `t3-local status` | Print slot state, active Model, pin state, and idle countdown | `--config`, `--url`, `--json` |
| `t3-local load <model>` | Warm or swap to a Launch Profile immediately | `--config`, `--url` |
| `t3-local unload` | Stop the active Inference Server after in-flight turns drain | `--config`, `--url` |
| `t3-local pin` | Prevent idle auto-unload for the active session | `--config`, `--url` |
| `t3-local unpin` | Re-enable idle auto-unload | `--config`, `--url` |
| `t3-local doctor` | Check config, server binaries, harnesses, T3 Code settings, and systemd | `--config`, `--fix` |

## Configuration

`t3-local` resolves its master YAML file from `$T3_LOCAL_CONFIG`, then `$XDG_CONFIG_HOME/t3-local/config.yaml`, then `~/.config/t3-local/config.yaml`.

### Daemon defaults

- `daemon.host`: `127.0.0.1`
- `daemon.port`: `11435`
- `daemon.startupTimeoutMs`: `120000`
- `daemon.idleTimeoutMs`: `900000`, set to `0` to disable idle unloading
- `daemon.queueTimeoutMs`: `30000`
- `daemon.stopGraceMs`: `5000`
- `daemon.preloadModel`: unset by default

### Managed harness files

- **Pi**: `~/.pi/agent/models.json` under `providers.t3-local`
- **OpenCode**: `~/.config/opencode/opencode.json` under `provider.t3-local`
- **Oh My Pi**: `~/.omp/agent/models.yml` under `providers.t3-local`, synced automatically when the file exists or when `--only omp` is passed

T3 Code runs interactive Pi threads with extensions enabled, while launching `pi --no-extensions` for background tasks such as title generation and thread forks. Writing static capability blocks into `models.json` keeps both interactive and background T3 Code flows working without harness plugins.

## Development

```bash
bun run typecheck
bun test
bun run build
```

All tests run without loading weights onto a GPU by injecting stub HTTP Inference Servers behind the `ServerSpawner` boundary and temporary directories behind filesystem path resolvers.

Project terminology and architectural decisions live in [GLOSSARY.md](./GLOSSARY.md) and [docs/adr](./docs/adr). See [CONTRIBUTING.md](./CONTRIBUTING.md) before opening a pull request.

## License

[MIT](./LICENSE)
