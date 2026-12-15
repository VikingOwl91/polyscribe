# PolyScribe

PolyScribe is a command-line tool for transcribing local audio and video, recording live audio, merging JSON transcripts, and transcribing YouTube audio. Whisper inference runs on your machine. YouTube and model downloads use external network services, and the optional cloud engines upload audio to Mistral or OpenRouter.

## Key capabilities

- Transcribe audio and video with a local Whisper model.
- Record from a PipeWire microphone and transcribe while recording.
- Fetch YouTube audio without requesting subtitles, then transcribe it locally; text output carries video metadata as YAML frontmatter.
- Optionally transcribe files with Mistral's Voxtral through the cloud API (`--engine voxtral-cloud`), or with a transcription model on OpenRouter (`--engine cloud --provider openrouter`).
- Optionally run a locally installed Voxtral wrapper before the Whisper fallback.
- Write JSON, TOML, and SRT files, or pipe JSON and transcript text through stdout.
- Manage Whisper models and run plugins that implement the PolyScribe protocol.

## Requirements

- Rust 1.88 or newer to build from source.
- A C/C++ toolchain, CMake, and libclang to build whisper.cpp bindings.
- `ffmpeg` on `PATH` for local audio/video transcription.
- `yt-dlp` on `PATH` for YouTube audio acquisition.
- A Whisper model for transcription. Models are not bundled.
- For `polyscribe record`, a running PipeWire session and `pw-record` on `PATH`.

## Installation

Build the CPU-default CLI from the repository:

```bash
cargo install --path crates/polyscribe-cli --locked
```

Or build it without installing:

```bash
cargo build --release --locked -p polyscribe-cli
# Binary: target/release/polyscribe
```

The build above is CPU-only. For an AMD ROCm/HIP build use:

```bash
cargo build --release --locked -p polyscribe-cli --features gpu-hip
```

For NVIDIA CUDA use `--features gpu-cuda` instead. GPU support is a build-time
feature; a CPU-only binary reports `Compiled-in backends: []` at `-vv` and uses
the CPU even when ROCm is installed.

## Quick start

Install a small English Whisper model. This command downloads it from Hugging Face:

```bash
polyscribe models add ggerganov/whisper.cpp ggml-tiny.en.bin
```

Transcribe a local audio file to JSON on stdout:

```bash
polyscribe transcribe --language en interview.wav > transcript.json
```

Write JSON, TOML, and SRT files into a directory:

```bash
polyscribe transcribe --language en -o transcripts interview.wav
```

Transcribe YouTube audio as SRT, or record from the default PipeWire source:

```bash
polyscribe youtube 'https://www.youtube.com/watch?v=VIDEO_ID' --language en --format srt
polyscribe record
```

## Configuration

Optional defaults (such as `engine = "auto"`, `gpu_backend`, `language`, `voxtral_model`, `provider`, `model`, `models_dir`, `plugins_dir`, or the `[cleanup]` rules) can be set in `~/.config/polyscribe/config.toml` (override via `POLYSCRIBE_CONFIG`). CLI flags override `config.toml`. See [Configuration and environment](docs/usage.md#configuration-and-environment).

## YouTube audio transcription

`polyscribe youtube URL` checks its local transcript cache (`$XDG_CACHE_HOME/polyscribe/youtube/v4/`) before fetching metadata and audio via `yt-dlp` (subtitles are never requested; use `--refresh` to bypass the cache).

By default, audio is transcribed locally (optional `POLYSCRIBE_VOXTRAL` wrapper, then Whisper). Passing `--engine voxtral-cloud` (or `--engine auto` with `~/.config/polyscribe/mistral_token`) uploads only the downloaded audio to Mistral's API; `--gpu-backend` selects `auto|cpu|cuda|hip` for the Whisper path, and `--cookies FILE` or `~/.config/polyscribe/youtube/cookies.txt` (`0600`) handles YouTube bot checks. `txt` output includes YAML metadata frontmatter unless `--no-frontmatter` is set. See [the YouTube reference](docs/usage.md#youtube).

## Optional cloud engines

`--engine voxtral-cloud` uploads audio to Mistral's Voxtral API on `transcribe` and `youtube` using `MISTRAL_API_KEY`, the system keyring (`polyscribe key set mistral`), or `~/.config/polyscribe/mistral_token` (`0600`). `--engine cloud --provider openrouter --model <id>` uploads it to OpenRouter instead (default model `openai/whisper-large-v3-turbo`), with the key from `OPENROUTER_API_KEY`, `polyscribe key set openrouter`, or `openrouter_token`; OpenRouter passes the audio on to the provider of the model. `--engine auto` activates the Mistral cloud only when `mistral_token` is present and falls back to local Whisper on cloud errors; the built-in default stays `whisper`. Transcripts stay raw; control tokens and bracketed annotations can be removed with opt-in rules, see [Text cleanup](docs/usage.md#text-cleanup). See [Transcription engines](docs/usage.md#transcription-engines) and [Optional Voxtral wrapper](docs/usage.md#optional-voxtral-wrapper) for details.

## Supported output formats

- `transcribe`: JSON, TOML, and SRT files when writing to a directory; pretty JSON on stdout when no output directory is selected.
- `youtube`: choose one format per run with `--format txt|srt|json` (default `txt`).
- `record`: finalized transcript segments as plain-text lines, or JSON lines with the global `--json` flag.

The commands have different output schemas. See [output behavior and piping](docs/usage.md#stdout-stderr-and-piping) before consuming output in a script.

## Configuration overview

- `WHISPER_MODEL` selects a specific local model. Otherwise, PolyScribe searches its transcription model directory and the model-download cache.
- `POLYSCRIBE_MODELS_DIR` overrides the transcription model directory.
- `POLYSCRIBE_YTDLP` selects a specific `yt-dlp` file; otherwise it is found on `PATH`.
- `POLYSCRIBE_VOXTRAL` selects the optional Voxtral wrapper executable.
- `MISTRAL_API_KEY`, the system keyring (`polyscribe key set mistral`), or the `mistral_token` file in the config directory provides the key for `--engine voxtral-cloud`, in that order; `OPENROUTER_API_KEY`, the keyring (`polyscribe key set openrouter`), and `openrouter_token` do the same for OpenRouter.
- `XDG_DATA_HOME`, `XDG_CACHE_HOME`, and `XDG_CONFIG_HOME` determine default model, transcript-cache, and configuration locations.
- `HF_TOKEN` is used for authenticated Hugging Face model requests when set.

The full environment-variable reference and defaults are in [usage](docs/usage.md#configuration-and-environment).

## Documentation

- [CLI usage and command reference](docs/usage.md)
- [Architecture and trust boundaries](docs/design.md)
- [FAQ](docs/faq.md)
- [Development and testing](docs/development.md)
- [CI checks](docs/ci.md)
- [Release and branch process](docs/releases.md)
- [Packaging notes](docs/release-packaging.md)
- [Changelog](CHANGELOG.md)
- [Roadmap](ROADMAP.md)

## Limitations and project maturity

PolyScribe is alpha software. Linux x86_64 is the CI-tested platform. The workspace does not compile on Windows yet; macOS is not covered by CI. CUDA and ROCm/HIP builds are optional and experimental, and CI does not verify GPU runtime behavior.

The Mistral cloud engine is covered by mock-server tests and one live run, not by CI; the OpenRouter provider only by mock-server tests so far. There is no automatic speaker diarization. The live microphone command requires PipeWire. YouTube transcription is audio-only, and a failed download is not retried through a caption path. Available commands are listed in `polyscribe --help`; older `stt` and `ytt` command names are not provided.

## License

PolyScribe is licensed under the MIT License. See [LICENSE](LICENSE).
