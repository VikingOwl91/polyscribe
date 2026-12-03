# CI checklist and job outline

## Platform and merge gate

- Gitea (`somegit.dev/Owlibou/polyscribe`) is the canonical repository for Git branches, pull requests, releases, and CI.
- Gitea Actions (`.gitea/workflows/ci.yml`, running on `ubuntu-26.04`) is authoritative for merge decisions. All required checks must pass on the exact commit at the PR head before merging into `main`.
- Changes to CI authority or required checks need review and must be reflected in this document and [the CI workflow](../.gitea/workflows/ci.yml).

## Local checklist

Run these commands from the workspace root:

- Format: `cargo fmt --all -- --check`
- Build: `cargo build --workspace --all-targets --locked`
- Tests: `cargo test --workspace --locked` (includes the plugin end-to-end tests; needs no network, models, or GPU)
- Lints: `cargo clippy --workspace --all-targets --locked -- -D warnings`
- MSRV: `cargo +1.88 check --workspace --all-targets --locked`
- E2E: the `e2e-transcribe` job downloads a SHA-256-pinned `ggml-tiny.en.bin` and runs `e2e_transcribe`, `integration_stream`, `integration_boundary`, `integration_live`, `integration_record`, and two tiny-compatible `integration_recovery` tests on CPU (`integration_record` uses a fake `pw-record`). Locally, set `POLYSCRIBE_E2E_MODEL=/path/to/ggml-tiny.en.bin` and run the matching `cargo test --locked -p polyscribe-cli --test <suite>` command. Run the full `integration_recovery` suite with a large model to verify the skipped-region fixture.

## Workflow notes

- See [`.gitea/workflows/ci.yml`](../.gitea/workflows/ci.yml) for the exact jobs (`test`, `msrv`, `e2e-transcribe`) and [the dependency script](../scripts/ci/install-system-deps.sh) for system packages (`build-essential`, `cmake`, `clang`, `libclang-dev`, `pkg-config`, `ffmpeg`).
- Model-backed tests skip with a note when `POLYSCRIBE_E2E_MODEL` is unset; `ffmpeg`-dependent tests skip when `ffmpeg` is absent.
- The reference plugin (`plugins/polyscribe-plugin-example`) is a workspace member and is built and exercised by the `test` job.
- GPU builds (`--features polyscribe-cli/gpu-cuda` or `--features polyscribe-cli/gpu-hip`) require dedicated GPU runners and are not exercised by default CI.
