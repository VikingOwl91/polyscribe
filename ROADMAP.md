# PolyScribe Roadmap

This file is the single roadmap in the repository (alongside [CHANGELOG.md](CHANGELOG.md), `docs/`, and the forge issue tracker). Completed work lives in [CHANGELOG.md](CHANGELOG.md), not here.

## Principles

- **Local-first and privacy-preserving:** local transcription is the default; remote engines (such as `voxtral-cloud`) are strictly opt-in, temporary audio is cleaned up, and cookies/tokens are never logged.
- **Low resource footprint:** bounded memory (windowed decoding), no permanent idle GPU load, and clean process/GPU teardown.
- **Platform focus:** Arch Linux / Wayland / Niri is the primary target for desktop dictation; cross-platform and mobile come only after the core and desktop flow are solid.
- **Dictation vs. commands:** spoken text and formatting/intent commands stay strictly separated; transcribed speech never triggers system actions without explicit mode and confirmation.

## Now (Desktop Quick Dictate MVP)

- **One-shot dictation flow:** capture microphone audio via `polyscribe record` and deliver the finalized transcript to clipboard and/or stdout, with clean GPU/process teardown.
- **Global hotkeys and Wayland/Niri text insertion:** toggle or push-to-talk hotkey integration and safe text injection into the focused window (with clipboard fallback where Wayland input is restricted).

## Next

- **Default config template & CLI (`config default` / `config init`):** generate a commented `config.toml` from the CLI (`--force` to reset) and ship `config.example.toml` for system packages (`/usr/share/doc/polyscribe/`).
- **Cloud speaker diarization:** add `--diarize` for `voxtral-cloud` (and `youtube`) carrying `speaker_id` through txt, srt, and json outputs; evaluate local diarization options later.
- **`--engine auto` for every cloud provider:** `auto` picks `voxtral-cloud` only when the `mistral_token` file exists, so OpenRouter and keyring-stored keys never count. Let it use the configured `provider`/`model` when that provider's key is in the keyring or token file (an env var alone stays ignored, since other tools set those too), and stop asking a provider that refused with a permanent error such as HTTP 401 or 402 (expired subscription) instead of uploading to it on every run.
- **Window boundary VAD & live window quality:** replace signal-level boundary heuristics with a real voice activity signal and improve `record` live-window word error rate without extra decode cost.
- **Reproducible ASR benchmarks & backend matrix:** benchmark download/decode/inference/postprocessing separately (RTF, WER/CER, RAM/VRAM) across Whisper backends, Voxtral Cloud, and candidate local engines such as Parakeet.
- **YouTube live cookie/bot-check smoke check:** keep a manual/non-offline regression check complementing the offline test suite in `youtube_offline.rs`.
- **Streaming URL ingestion:** wire `--source <URL>` into the shared streaming pipeline.
- **Optional local post-processing / formatting intent mode:** structured formatting from spoken instructions while keeping raw transcripts accessible.
- **Tiny GUI evaluation:** benchmark lightweight UI candidates (e.g. Slint vs. egui) for a minimal recording overlay and settings UI.
- **OSS release hardening & cross-OS CI:** automate Gitea release binary tarballs (and coordinate AUR `polyscribe-bin` publishing in `Owlibou`), plus add macOS/Windows CPU CI checks.

## Later / Ideas

- **CLI polish:** reject unknown `--language` values early, replace the hand-maintained language table (`isolang` or generated from whisper.cpp), add `--out-format json|srt|toml|all`, `--jobs N` parallel file transcription, and `--log-format json`.
- **Polyscribe Mobile:** evaluate on-device ASR, Android IME / share sheet, and Sailfish once the desktop/core foundation is stable.

## Dropped / Non-goals

- **Local Voxtral via `mistralrs`:** tested and dropped on 2026-11-24 (no AMD HIP/ROCm/Vulkan GPU support and `regex < 1.13` pin).
- **Legacy `stt` / `ytt` commands & Home Assistant bridge:** not part of this repository.
- **Cloud streaming for live `record`:** microphone live streaming stays local.
