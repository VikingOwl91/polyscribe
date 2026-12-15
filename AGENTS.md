# PolyScribe Repository Guide

This repository is the single source of truth (SSOT) for PolyScribe code, documentation, and roadmap.

## Repository map

- **Crates:**
  - `crates/polyscribe-core/`: transcription pipeline, chunked/streaming audio, Whisper backend, cloud backend (`cloud/`, one `CloudProvider` preset per service: Mistral and OpenRouter; engines `voxtral-cloud` and `cloud`), text cleanup rules (`cleanup.rs`: opt-in regex rules keyed by model id glob), `ConfigService`, and model manager.
  - `crates/polyscribe-cli/`: CLI parsing and subcommands (`transcribe`, `record`, `youtube`, `models`, `plugins`, `key`, `completions`, `man`).
  - `crates/polyscribe-host/`, `crates/polyscribe-protocol/`, `plugins/`: plugin protocol, host runner, and example plugin.
- **Top-level docs:**
  - `README.md`: project overview, installation, and quickstart.
  - `ROADMAP.md`: open work and recorded non-goals (`Now` / `Next` / `Later` / `Dropped`).
  - `CHANGELOG.md`: shipped user-visible changes.
  - `CONTRIBUTING.md`: contribution rules and commit conventions.
- **`docs/`:**
  - `docs/usage.md`: authoritative CLI reference (flags, `config.toml`, environment variables).
  - `docs/design.md`: architecture and trust boundaries.
  - `docs/faq.md`: common user questions and defaults.
  - `docs/development.md`, `docs/ci.md`, `docs/releases.md`, `docs/release-packaging.md`: build, CI, release, and packaging guides.
  - `docs/benchmarks/`: recorded measurements and benchmark notes.
  - `docs/audits/`: repository audit snapshots (such as `2026.md`).
  - `.gitea/workflows/ci.yml`: authoritative Gitea Actions CI workflow (`ubuntu-26.04`).

## Documentation hygiene

- **Update docs in the same change:** any change to CLI flags, `config.toml` keys, environment variables, defaults, or user-visible behavior updates `docs/usage.md` (and `README.md` or `docs/faq.md` if affected) in the same commit or PR.
- **Keep `ROADMAP.md` and `CHANGELOG.md` strictly separated:** `ROADMAP.md` holds open work and dropped approaches only. When a roadmap item ships, remove it from `ROADMAP.md` and add the entry to `CHANGELOG.md`.
- **Keep `AGENTS.md` current:** update this file in the same change whenever crate layout, doc locations, or standard build/test commands change.
- **One source per topic:** do not reintroduce duplicate backlogs (such as `TODO.md`) or duplicate flag tables across multiple docs; link to `docs/usage.md` instead.
- **Facts only, valid links:** never document proposals or unimplemented ideas as shipped features, cite `docs/benchmarks/` for performance claims, use relative Markdown links, and grep for broken references whenever a file is moved or deleted.

## Standard checks

- Tests: `cargo test --workspace`
- Lint: `cargo clippy --workspace --all-targets -- -D warnings`
- Reproducible install: `cargo install --path crates/polyscribe-cli --locked` (add `--features gpu-hip` for AMD ROCm or `--features gpu-cuda` for NVIDIA).
