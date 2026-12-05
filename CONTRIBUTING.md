# Contributing to T3 Local

Contributions are welcome. Keep changes focused, tested at external boundaries, and aligned with the repository's vocabulary and architectural boundaries.

## Setup and checks

```bash
bun install
bun run typecheck
bun test
bun run build
```

All checks run on every pull request in GitHub Actions.

## Architecture and vocabulary

- Read [GLOSSARY.md](./GLOSSARY.md) before naming new types, CLI output, or docs. Use canonical terms such as **Inference Server**, **Agent Harness**, **Model**, **Launch Profile**, and **Proxy Daemon**, and avoid listed synonyms.
- Read [docs/adr](./docs/adr) before changing integration boundaries, proxy routing, single-slot VRAM guarantees, or static harness sync behavior.

## Testing guidelines

- Test external behavior at process, HTTP, and filesystem seams rather than internal private helpers.
- Keep Proxy Daemon and lifecycle tests hardware-independent using the `ServerSpawner` stub seam.
- Keep `scan`, `sync`, and `doctor` tests isolated to temporary directories with explicit path overrides.
