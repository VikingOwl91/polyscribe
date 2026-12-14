use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum GpuBackend {
    Auto,
    Cpu,
    Cuda,
    Hip,
}

impl From<polyscribe_core::config::ConfigGpuBackend> for GpuBackend {
    fn from(value: polyscribe_core::config::ConfigGpuBackend) -> Self {
        match value {
            polyscribe_core::config::ConfigGpuBackend::Auto => Self::Auto,
            polyscribe_core::config::ConfigGpuBackend::Cpu => Self::Cpu,
            polyscribe_core::config::ConfigGpuBackend::Cuda => Self::Cuda,
            polyscribe_core::config::ConfigGpuBackend::Hip => Self::Hip,
        }
    }
}

impl From<GpuBackend> for polyscribe_core::backend::BackendKind {
    fn from(value: GpuBackend) -> Self {
        match value {
            GpuBackend::Auto => Self::Auto,
            GpuBackend::Cpu => Self::Cpu,
            GpuBackend::Cuda => Self::Cuda,
            GpuBackend::Hip => Self::Hip,
        }
    }
}

/// The transcription engine. `whisper` is the local default; the `voxtral-*`
/// engine transcribes with Mistral's Voxtral models through the Mistral cloud
/// API (`voxtral-cloud`, needs a Mistral API key). `auto` uses the cloud only
/// when the `mistral_token` file is configured (the `MISTRAL_API_KEY` env var
/// alone does not activate it), otherwise the local whisper engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Engine {
    Whisper,
    VoxtralCloud,
    Auto,
}

/// The default of `--engine`. To make `auto` the default later, change this
/// one constant.
pub const DEFAULT_ENGINE: Engine = Engine::Whisper;

impl Default for Engine {
    fn default() -> Self {
        DEFAULT_ENGINE
    }
}

impl From<polyscribe_core::config::ConfigEngine> for Engine {
    fn from(value: polyscribe_core::config::ConfigEngine) -> Self {
        match value {
            polyscribe_core::config::ConfigEngine::Whisper => Self::Whisper,
            polyscribe_core::config::ConfigEngine::VoxtralCloud => Self::VoxtralCloud,
            polyscribe_core::config::ConfigEngine::Auto => Self::Auto,
        }
    }
}

/// A cloud provider whose API key `polyscribe key` manages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KeyProvider {
    /// Mistral (engine `voxtral-cloud`)
    Mistral,
}

impl KeyProvider {
    pub fn preset(self) -> &'static polyscribe_core::cloud::CloudProvider {
        match self {
            Self::Mistral => &polyscribe_core::cloud::MISTRAL,
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum KeyCmd {
    /// Store a provider's API key in the system keyring. The key is read
    /// from a hidden prompt, or from the first line of stdin when stdin is
    /// not a terminal; it is never taken from the command line.
    Set { provider: KeyProvider },
    /// Remove a provider's API key from the system keyring
    Rm { provider: KeyProvider },
    /// Show where each provider's API key comes from (never the key)
    Status,
}

#[derive(Debug, Clone, Args)]
pub struct OutputOpts {
    /// Request structured JSON where supported; suppress decorative logs
    #[arg(long, global = true, action = clap::ArgAction::SetTrue)]
    pub json: bool,
    /// Reduce informational output; errors and warnings remain visible
    #[arg(long, global = true, action = clap::ArgAction::SetTrue)]
    pub quiet: bool,
}

#[derive(Debug, Parser)]
#[command(
    name = "polyscribe",
    version,
    about = "PolyScribe – local-first transcription and plugins",
    propagate_version = true,
    arg_required_else_help = true
)]
pub struct Cli {
    /// Global output options
    #[command(flatten)]
    pub output: OutputOpts,

    /// Increase verbosity (-v, -vv)
    #[arg(short, long, action = clap::ArgAction::Count)]
    pub verbose: u8,

    /// Never prompt for user input (non-interactive mode)
    #[arg(long, default_value_t = false)]
    pub no_interaction: bool,

    /// Disable progress bars/spinners
    #[arg(long, default_value_t = false)]
    pub no_progress: bool,

    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Transcribe audio/video files or merge existing transcripts
    Transcribe {
        /// Output file or directory (date prefix is added when directory)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Merge multiple inputs into one output
        #[arg(short = 'm', long, default_value_t = false)]
        merge: bool,

        /// Write both merged and per-input outputs (requires -o dir)
        #[arg(long, default_value_t = false)]
        merge_and_separate: bool,

        /// Language code hint, e.g. en or de; required for audio/video inputs
        #[arg(long)]
        language: Option<String>,

        /// Prompt for a speaker label per input file
        #[arg(long, default_value_t = false)]
        set_speaker_names: bool,

        /// Transcription engine: whisper (local), voxtral-cloud (Mistral
        /// cloud API, uploads the audio, needs a Mistral API key), or auto
        /// (voxtral-cloud only when the mistral_token file is configured,
        /// else local whisper; cloud failures fall back to local whisper).
        /// Defaults to config.toml `engine` or `whisper`.
        #[arg(long, value_enum)]
        engine: Option<Engine>,

        /// Voxtral model id for voxtral-cloud (default:
        /// voxtral-mini-transcribe-3).
        #[arg(long)]
        voxtral_model: Option<String>,

        /// Acknowledge that voxtral-cloud uploads audio to the Mistral API;
        /// suppresses the one-time warning (or set POLYSCRIBE_CLOUD_OK=1).
        #[arg(long, default_value_t = false)]
        yes: bool,

        /// Transcription backend among those compiled in (auto|cpu|cuda|hip).
        /// GPU backends require a build with the matching cargo feature
        /// (gpu-cuda, gpu-hip). Defaults to config.toml `gpu_backend` or `auto`.
        /// Only used with --engine whisper.
        #[arg(long, value_enum)]
        gpu_backend: Option<GpuBackend>,

        /// Reserved for future GPU layer offload control; currently unused.
        #[arg(long, default_value_t = 0, hide = true)]
        gpu_layers: usize,

        /// Input paths: audio/video files or JSON transcripts
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
    },

    /// Record the microphone and transcribe it while it records
    Record {
        /// The Whisper model to use: a path to a model file, or the name of
        /// a model in the models directory. Without it the model is found
        /// the way `transcribe` finds it.
        #[arg(long)]
        model: Option<String>,

        /// Language code of the recording, e.g. en, de. Without it the
        /// language is detected for multilingual models; English-only models
        /// use English and reject non-English hints.
        #[arg(long)]
        language: Option<String>,

        /// The PipeWire node to record from, e.g. voice_arctis_mono.
        /// Without it the default source of the session is used.
        #[arg(long)]
        device: Option<String>,

        /// Live window length in seconds; defaults to 5 and must be at least 2
        #[arg(long)]
        window: Option<f64>,

        /// Write the transcript to this file as well, replacing its contents
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Transcription backend among those compiled in (auto|cpu|cuda|hip).
        /// GPU backends require a build with the matching cargo feature
        /// (gpu-cuda, gpu-hip). Defaults to config.toml `gpu_backend` or `auto`.
        #[arg(long, value_enum)]
        gpu_backend: Option<GpuBackend>,
    },

    /// Manage Whisper GGUF models (Hugging Face)
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },

    /// Discover and run plugins
    Plugins {
        #[command(subcommand)]
        cmd: PluginsCmd,
    },

    /// Manage cloud API keys in the system keyring
    Key {
        #[command(subcommand)]
        cmd: KeyCmd,
    },

    /// Generate shell completions to stdout
    Completions {
        /// Shell to generate completions for
        #[arg(value_parser = ["bash", "zsh", "fish", "powershell", "elvish"])]
        shell: String,
    },

    /// Generate a man page to stdout
    Man,

    /// Download and transcribe YouTube audio
    #[command(name = "youtube")]
    YouTube {
        /// YouTube URL (watch, youtu.be, embed, or shorts)
        url: String,

        /// Language hint, e.g. en or de. Without it the engine detects language.
        #[arg(long)]
        language: Option<String>,

        /// Output format: txt, srt, or json.
        #[arg(long, default_value = "txt")]
        format: String,

        /// Output file path. Without it the transcript goes to stdout.
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Deprecated. Accepted for compatibility and has no effect.
        #[arg(long, default_value_t = true)]
        prefer_manual: bool,

        /// Ignore a cached transcript and acquire it again.
        #[arg(long)]
        refresh: bool,

        /// Cookie file override. Otherwise use the config directory's youtube/cookies.txt.
        #[arg(long, value_name = "FILE", conflicts_with = "no_cookies")]
        cookies: Option<PathBuf>,

        /// Ignore stored cookies and run anonymously, with transcript caching.
        #[arg(long)]
        no_cookies: bool,

        /// Unsupported. YouTube transcription uses audio only.
        #[arg(long, conflicts_with = "audio_only")]
        captions_only: bool,

        /// Compatibility alias. Audio transcription is the default.
        #[arg(long, conflicts_with = "captions_only")]
        audio_only: bool,

        /// Omit the YAML metadata frontmatter from txt output. srt and json are unchanged.
        #[arg(long)]
        no_frontmatter: bool,

        /// Transcription engine: whisper (local: the optional POLYSCRIBE_VOXTRAL
        /// wrapper, then local Whisper), voxtral-cloud (Mistral cloud API,
        /// uploads the downloaded audio, needs a Mistral API key, no fallback),
        /// or auto (voxtral-cloud only when the mistral_token file is
        /// configured, with a local fallback on cloud errors; else the local
        /// path directly). Defaults to config.toml `engine` or `whisper`.
        #[arg(long, value_enum)]
        engine: Option<Engine>,

        /// Voxtral model id for voxtral-cloud (default:
        /// voxtral-mini-transcribe-3).
        #[arg(long)]
        voxtral_model: Option<String>,

        /// Acknowledge that voxtral-cloud uploads audio to the Mistral API;
        /// suppresses the one-time warning (or set POLYSCRIBE_CLOUD_OK=1).
        #[arg(long, default_value_t = false)]
        yes: bool,

        /// Transcription backend among those compiled in (auto|cpu|cuda|hip).
        /// GPU backends require a build with the matching cargo feature
        /// (gpu-cuda, gpu-hip). Defaults to config.toml `gpu_backend` or `auto`.
        #[arg(long, value_enum)]
        gpu_backend: Option<GpuBackend>,
    },
}

#[derive(Debug, Clone, Parser)]
pub struct ModelCommon {
    /// Concurrency for ranged downloads
    #[arg(long, default_value_t = 4)]
    pub concurrency: usize,
    /// Limit download rate in bytes/sec (approximate)
    #[arg(long)]
    pub limit_rate: Option<u64>,
}

#[derive(Debug, Subcommand)]
pub enum ModelsCmd {
    /// List installed and discovered models
    Ls {
        #[command(flatten)]
        common: ModelCommon,
    },
    /// Add or update a model
    Add {
        /// Hugging Face repo, e.g. ggml-org/models
        repo: String,
        /// File name in repo (e.g., gguf-tiny-q4_0.bin)
        file: String,
        #[command(flatten)]
        common: ModelCommon,
    },
    /// Remove a model by alias or file name
    Rm {
        alias: String,
        #[command(flatten)]
        common: ModelCommon,
    },
    /// Verify model file integrity by alias or file name
    Verify {
        alias: String,
        #[command(flatten)]
        common: ModelCommon,
    },
    /// Update Hugging Face models (local files are skipped)
    Update {
        #[command(flatten)]
        common: ModelCommon,
    },
    /// Launch the interactive model downloader (lists Hugging Face models)
    Download,
    /// Clear the cached Hugging Face model manifest (force fresh fetch)
    ClearCache,
    /// Garbage-collect unreferenced files and stale manifest entries
    Gc {
        #[command(flatten)]
        common: ModelCommon,
    },
    /// Search a repo for .bin and .gguf model files
    Search {
        /// Hugging Face repo, e.g. ggml-org/models
        repo: String,
        /// Optional substring to filter filenames
        #[arg(long)]
        query: Option<String>,
        #[command(flatten)]
        common: ModelCommon,
    },
}

#[derive(Debug, Subcommand)]
pub enum PluginsCmd {
    /// List installed plugins
    List,
    /// Show a plugin's capabilities (as JSON)
    Info {
        /// Plugin short name, e.g., "example"
        name: String,
    },
    /// Run a plugin command (JSON-RPC over NDJSON via stdio)
    Run {
        /// Plugin short name
        name: String,
        /// Command name in plugin's API
        command: String,
        /// JSON payload string (must not be named --json: that clashes with
        /// the global --json output flag)
        #[arg(long)]
        payload: Option<String>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn test_gpu_backend_values() {
        // Unspecified on CLI falls back to config.toml or Auto at dispatch time
        let cli = Cli::try_parse_from(["polyscribe", "transcribe", "a.json"]).unwrap();
        let Commands::Transcribe {
            gpu_backend,
            engine,
            ..
        } = cli.command
        else {
            panic!("expected transcribe command");
        };
        assert!(gpu_backend.is_none());
        assert!(engine.is_none());
        // Supported values parse
        for value in ["auto", "cpu", "cuda", "hip"] {
            Cli::try_parse_from(["polyscribe", "transcribe", "--gpu-backend", value, "a.json"])
                .unwrap();
        }
        // Vulkan is not a supported backend and must be rejected by the CLI
        let err = Cli::try_parse_from([
            "polyscribe",
            "transcribe",
            "--gpu-backend",
            "vulkan",
            "a.json",
        ])
        .expect_err("vulkan must not be an accepted backend value");
        let msg = err.to_string();
        assert!(
            msg.contains("invalid value") && msg.contains("cuda"),
            "error should explain valid values, got: {msg}"
        );
    }

    #[test]
    fn test_engine_values() {
        for value in ["whisper", "voxtral-cloud", "auto"] {
            let cli = Cli::try_parse_from([
                "polyscribe",
                "transcribe",
                "--engine",
                value,
                "--voxtral-model",
                "some-model",
                "--yes",
                "a.json",
            ])
            .unwrap();
            let Commands::Transcribe {
                engine,
                voxtral_model,
                yes,
                ..
            } = cli.command
            else {
                panic!("expected transcribe command");
            };
            assert!(voxtral_model.as_deref() == Some("some-model"));
            assert!(yes);
            match value {
                "whisper" => assert_eq!(engine, Some(Engine::Whisper)),
                "voxtral-cloud" => assert_eq!(engine, Some(Engine::VoxtralCloud)),
                "auto" => assert_eq!(engine, Some(Engine::Auto)),
                _ => unreachable!(),
            }
        }
        let err = Cli::try_parse_from(["polyscribe", "transcribe", "--engine", "gpt", "a.json"])
            .expect_err("unknown engine must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("invalid value") && msg.contains("voxtral-cloud"),
            "error should explain valid values, got: {msg}"
        );
    }

    #[test]
    fn test_models_subcommands_parse() {
        for args in [
            &["models", "ls"][..],
            &["models", "add", "repo", "file.bin"][..],
            &["models", "rm", "alias"][..],
            &["models", "verify", "alias"][..],
            &["models", "update"][..],
            &["models", "download"][..],
            &["models", "clear-cache"][..],
            &["models", "gc"][..],
            &["models", "search", "repo"][..],
        ] {
            let mut full = vec!["polyscribe"];
            full.extend_from_slice(args);
            Cli::try_parse_from(full).unwrap();
        }
    }

    #[test]
    fn test_plugins_subcommands_parse() {
        for args in [
            &["plugins", "list"][..],
            &["plugins", "info", "example"][..],
            &["plugins", "run", "example", "generate_metadata"][..],
        ] {
            let mut full = vec!["polyscribe"];
            full.extend_from_slice(args);
            Cli::try_parse_from(full).unwrap();
        }
    }

    #[test]
    fn test_transcribe_requires_inputs() {
        assert!(Cli::try_parse_from(["polyscribe", "transcribe"]).is_err());
    }

    #[test]
    fn test_record_parses() {
        let cli = Cli::try_parse_from(["polyscribe", "record"]).unwrap();
        let Commands::Record {
            model,
            language,
            device,
            window,
            output,
            gpu_backend,
        } = cli.command
        else {
            panic!("expected the record command");
        };
        // The language is selected automatically when no language is given.
        assert!(language.is_none());
        assert!(model.is_none());
        assert!(device.is_none());
        assert!(window.is_none());
        assert!(output.is_none());
        assert!(gpu_backend.is_none());

        // The flags of the command.
        Cli::try_parse_from([
            "polyscribe",
            "record",
            "--model",
            "/models/ggml-base.bin",
            "--language",
            "de",
            "--device",
            "voice_arctis_mono",
            "--window",
            "8",
            "--output",
            "out.txt",
        ])
        .unwrap();
    }

    #[test]
    fn youtube_modes_parse_and_exclude_each_other() {
        Cli::try_parse_from([
            "polyscribe",
            "youtube",
            "https://youtu.be/dQw4w9WgXcQ",
            "--refresh",
        ])
        .unwrap();
        Cli::try_parse_from([
            "polyscribe",
            "youtube",
            "https://youtu.be/dQw4w9WgXcQ",
            "--captions-only",
        ])
        .unwrap();
        Cli::try_parse_from([
            "polyscribe",
            "youtube",
            "https://youtu.be/dQw4w9WgXcQ",
            "--audio-only",
        ])
        .unwrap();
        Cli::try_parse_from([
            "polyscribe",
            "youtube",
            "https://youtu.be/dQw4w9WgXcQ",
            "--prefer-manual",
        ])
        .unwrap();
        assert!(
            Cli::try_parse_from([
                "polyscribe",
                "youtube",
                "https://youtu.be/dQw4w9WgXcQ",
                "--audio-only",
                "--captions-only",
            ])
            .is_err()
        );
    }

    #[test]
    fn youtube_engine_options_parse_with_shared_default() {
        let url = "https://youtu.be/dQw4w9WgXcQ";
        // Unspecified on CLI falls back to config.toml or DEFAULT_ENGINE / Auto.
        let cli = Cli::try_parse_from(["polyscribe", "youtube", url]).unwrap();
        let Commands::YouTube {
            engine,
            voxtral_model,
            yes,
            gpu_backend,
            ..
        } = cli.command
        else {
            panic!("expected youtube command");
        };
        assert!(engine.is_none());
        assert!(voxtral_model.is_none());
        assert!(!yes);
        assert!(gpu_backend.is_none());
        // All engine values parse, with model and --yes.
        for value in ["whisper", "voxtral-cloud", "auto"] {
            let cli = Cli::try_parse_from([
                "polyscribe",
                "youtube",
                url,
                "--engine",
                value,
                "--voxtral-model",
                "some-model",
                "--yes",
            ])
            .unwrap();
            let Commands::YouTube {
                engine,
                voxtral_model,
                yes,
                ..
            } = cli.command
            else {
                panic!("expected youtube command");
            };
            assert!(voxtral_model.as_deref() == Some("some-model"));
            assert!(yes);
            match value {
                "whisper" => assert_eq!(engine, Some(Engine::Whisper)),
                "voxtral-cloud" => assert_eq!(engine, Some(Engine::VoxtralCloud)),
                "auto" => assert_eq!(engine, Some(Engine::Auto)),
                _ => unreachable!(),
            }
        }
        let cli =
            Cli::try_parse_from(["polyscribe", "youtube", url, "--gpu-backend", "cpu"]).unwrap();
        let Commands::YouTube { gpu_backend, .. } = cli.command else {
            panic!("expected youtube command");
        };
        assert_eq!(gpu_backend, Some(GpuBackend::Cpu));
        let err = Cli::try_parse_from(["polyscribe", "youtube", url, "--engine", "gpt"])
            .expect_err("unknown engine must be rejected");
        let msg = err.to_string();
        assert!(
            msg.contains("invalid value") && msg.contains("voxtral-cloud"),
            "error should explain valid values, got: {msg}"
        );
    }

    #[test]
    fn test_record_needs_no_argument() {
        // The command takes no positional argument.
        assert!(Cli::try_parse_from(["polyscribe", "record", "extra"]).is_err());
    }

    #[test]
    fn test_completions_and_man_parse() {
        Cli::try_parse_from(["polyscribe", "completions", "bash"]).unwrap();
        Cli::try_parse_from(["polyscribe", "man"]).unwrap();
        assert!(Cli::try_parse_from(["polyscribe", "completions", "nope"]).is_err());
    }
}
