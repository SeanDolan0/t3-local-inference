# T3 Local

Local model server lifecycle and configuration synchronization for coding agent harnesses used inside T3 Code.

## Language

**Inference Server**:
A local service process holding model weights in memory and serving an inference API, such as `llama-server` or TabbyAPI.
_Avoid_: backend, runner, model host

**Agent Harness**:
A coding agent runtime wired into T3 Code via ACP or a native driver, such as `omp` or `opencode`.
_Avoid_: client, wrapper, agent framework

**Model**:
A set of local weights together with its serving parameters, such as context length, quantization, and reasoning support.
_Avoid_: checkpoint, weights, LLM

**Local Agent**:
A configured pairing of one Agent Harness with one or more local Inference Servers exposed inside T3 Code.
_Avoid_: local LLM, local provider, local assistant

**Launch Profile**:
A declarative configuration binding a Model to an Inference Server and its hardware-specific runtime flags, such as context length, GPU offload, and reasoning mode.
_Avoid_: preset, recipe, server config

**Proxy Daemon**:
A local OpenAI-compatible HTTP server sitting between Agent Harnesses and Inference Servers on a fixed loopback port.
_Avoid_: router, gateway, middleware

**Thinking Level**:
A discrete reasoning budget tier supported by a Model (such as `off`, `low`, `medium`, `high`, or `xhigh`), declared on a Launch Profile and synchronized to Agent Harnesses.
_Avoid_: reasoning preset, effort tier
