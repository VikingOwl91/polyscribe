# Branching and releases

PolyScribe uses a single long-lived branch (`main`) on Gitea (`somegit.dev/Owlibou/polyscribe`).

## Branches and pull requests

| Branch | Purpose |
|---|---|
| `main` | Integration and release branch. Protected by CI checks on every PR. |
| `feat/<topic>`, `fix/<topic>`, `chore/<topic>` | Short-lived branches off `main`, merged via PR and deleted after merge. |

Rules:

- Work happens on short-lived branches off `main`, never directly on `main`.
- Pull requests target `main` on Gitea. Every required check in [the CI checklist](ci.md) must pass on the PR head before merge.
- No force-push or history rewrite on `main`.
- Commits should be focused and follow Conventional Commits (`feat:`, `fix:`, `docs:`, `build:`, `refactor:`, `test:`, `chore:`).

## Releasing

1. **Prepare** on a release PR against `main`:
   - Bump the workspace version in `Cargo.toml` and `Cargo.lock` (all workspace members inherit the version).
   - Move `CHANGELOG.md` entries from `## Unreleased` into a dated `## vX.Y.Z - YYYY-MM-DD` section.
   - Update `README.md` or `docs/` if user-visible behavior changed.
2. **Verify**: confirm [Gitea Actions CI](../.gitea/workflows/ci.yml) passes on the merged `main` commit and smoke-test real inference locally.
3. **Tag** the release commit on `main` with an annotated, GPG-signed tag:
   `git tag -s -a vX.Y.Z <commit>` (an unsigned tag is not a release).
4. **Publish** the release on Gitea with the tag, release notes, and a source archive (`git archive`) plus its SHA-256 checksum.

## What is not published yet

- No packages on crates.io, and no prebuilt binary archives or AUR packages yet. PolyScribe is installed from source (`cargo install --path crates/polyscribe-cli --locked`); see [release packaging](release-packaging.md) for distribution notes.
