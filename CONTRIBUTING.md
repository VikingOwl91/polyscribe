# Contributing to PolyScribe

Thanks for your interest in contributing. This guide explains the workflow and checklist before opening a Pull Request.

The repository is a Cargo workspace: `polyscribe-core` (engine), `polyscribe-cli` (the `polyscribe` binary), `polyscribe-host` / `polyscribe-protocol` (plugin system), and `plugins/polyscribe-plugin-example` (reference plugin).

## Workflow

1. Fork the repository on Gitea (`somegit.dev/Owlibou/polyscribe`).
2. Create a short-lived branch off `main`:
   - `git checkout -b feat/short-description` (or `fix/...`, `chore/...`)
3. Make focused commits using Conventional Commits (`feat:`, `fix:`, `docs:`, `build:`, `refactor:`, `test:`, `chore:`).
4. Run the developer checklist below.
5. Push and open a Pull Request against `main` on Gitea.

See [branching and releases](docs/releases.md) and [the CI checklist](docs/ci.md) for branch rules and merge gates.

## Developer checklist (before opening a PR)

- Format: `cargo fmt --all -- --check`
- Build: `cargo build --workspace --all-targets --locked`
- Tests: `cargo test --workspace --locked` (runs all workspace tests without network, models, or GPU)
- Lints: `cargo clippy --workspace --all-targets --locked -- -D warnings`
- MSRV: `cargo +1.88 check --workspace --all-targets --locked` (when changing dependencies or std APIs)
- Docs: update `README.md` / `docs/usage.md` for user-visible changes and add a short note under `## Unreleased` in `CHANGELOG.md` when appropriate
- Tests for changes: add or update tests for bug fixes and new features

## Local development tips

- Use `cargo run -p polyscribe-cli -- <args>` during development.
- Prerequisites: `ffmpeg` on `PATH`; for GPU builds, install the matching runtime (CUDA/ROCm) and pass `--features gpu-cuda` or `--features gpu-hip` to `polyscribe-cli`.
- Some tests simulate GPU detection using env vars (`POLYSCRIBE_TEST_FORCE_*`); do not rely on these flags in production code paths.
- Workspace lints (`[workspace.lints]`) deny unused imports; CI enforces clippy with warnings as errors.

## Code of conduct

Be respectful and constructive. Assume good intent.
