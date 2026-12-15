// SPDX-License-Identifier: MIT

use crate::cleanup::CleanupConfig;
use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use std::env;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

pub struct ConfigService;

impl ConfigService {
    pub const ENV_CONFIG: &'static str = "POLYSCRIBE_CONFIG";
    pub const ENV_NO_CACHE_MANIFEST: &'static str = "POLYSCRIBE_NO_CACHE_MANIFEST";
    pub const ENV_MANIFEST_TTL_SECONDS: &'static str = "POLYSCRIBE_MANIFEST_TTL_SECONDS";
    pub const ENV_MODELS_DIR: &'static str = "POLYSCRIBE_MODELS_DIR";
    pub const ENV_USER_AGENT: &'static str = "POLYSCRIBE_USER_AGENT";
    pub const ENV_HTTP_TIMEOUT_SECS: &'static str = "POLYSCRIBE_HTTP_TIMEOUT_SECS";
    pub const ENV_HF_REPO: &'static str = "POLYSCRIBE_HF_REPO";
    pub const ENV_CACHE_FILENAME: &'static str = "POLYSCRIBE_MANIFEST_CACHE_FILENAME";

    pub const DEFAULT_USER_AGENT: &'static str = "polyscribe/0.1";
    pub const DEFAULT_DOWNLOADER_UA: &'static str = "polyscribe-model-downloader/1";
    pub const DEFAULT_HF_REPO: &'static str = "ggerganov/whisper.cpp";
    pub const DEFAULT_CACHE_FILENAME: &'static str = "hf_manifest_whisper_cpp.json";
    pub const DEFAULT_HTTP_TIMEOUT_SECS: u64 = 8;
    pub const DEFAULT_MANIFEST_CACHE_TTL_SECONDS: u64 = 24 * 60 * 60;

    pub fn project_dirs() -> Option<directories::ProjectDirs> {
        directories::ProjectDirs::from("dev", "polyscribe", "polyscribe")
    }

    pub fn default_plugins_dir() -> Option<PathBuf> {
        Self::project_dirs().map(|d| d.data_dir().join("plugins"))
    }

    pub fn manifest_cache_dir() -> Option<PathBuf> {
        Self::project_dirs().map(|d| d.cache_dir().join("manifest"))
    }

    pub fn bypass_manifest_cache() -> bool {
        env::var(Self::ENV_NO_CACHE_MANIFEST).is_ok()
    }

    pub fn manifest_cache_ttl_seconds() -> u64 {
        env::var(Self::ENV_MANIFEST_TTL_SECONDS)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(Self::DEFAULT_MANIFEST_CACHE_TTL_SECONDS)
    }

    pub fn manifest_cache_filename() -> String {
        env::var(Self::ENV_CACHE_FILENAME)
            .unwrap_or_else(|_| Self::DEFAULT_CACHE_FILENAME.to_string())
    }

    /// Resolve the models directory: `POLYSCRIBE_MODELS_DIR` override, then
    /// the `Config` override, then the canonical default shared with model
    /// discovery (`crate::models_dir_path`). Keeping one default here is what
    /// makes the downloader and `transcribe` agree on the directory in every
    /// build mode (audit F-02).
    pub fn models_dir(cfg: Option<&Config>) -> Option<PathBuf> {
        if let Ok(env_dir) = env::var(Self::ENV_MODELS_DIR)
            && !env_dir.is_empty()
        {
            return Some(PathBuf::from(env_dir));
        }
        if let Some(c) = cfg
            && let Some(dir) = c.models_dir.clone()
        {
            return Some(dir);
        }
        Some(crate::models_dir_path())
    }

    pub fn user_agent() -> String {
        env::var(Self::ENV_USER_AGENT).unwrap_or_else(|_| Self::DEFAULT_USER_AGENT.to_string())
    }

    pub fn downloader_user_agent() -> String {
        env::var(Self::ENV_USER_AGENT).unwrap_or_else(|_| Self::DEFAULT_DOWNLOADER_UA.to_string())
    }

    pub fn http_timeout_secs() -> u64 {
        env::var(Self::ENV_HTTP_TIMEOUT_SECS)
            .ok()
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(Self::DEFAULT_HTTP_TIMEOUT_SECS)
    }

    pub fn hf_repo() -> String {
        env::var(Self::ENV_HF_REPO).unwrap_or_else(|_| Self::DEFAULT_HF_REPO.to_string())
    }

    pub fn hf_api_base_for(repo: &str) -> String {
        format!("https://huggingface.co/api/models/{}", repo)
    }

    pub fn manifest_cache_path() -> Option<PathBuf> {
        let dir = Self::manifest_cache_dir()?;
        Some(dir.join(Self::manifest_cache_filename()))
    }

    /// Path of the user configuration file: `POLYSCRIBE_CONFIG` when set and
    /// non-empty, otherwise `config.toml` inside the polyscribe config dir.
    pub fn config_path() -> Option<PathBuf> {
        if let Some(p) = env::var_os(Self::ENV_CONFIG).filter(|p| !p.is_empty()) {
            return Some(PathBuf::from(p));
        }
        Self::project_dirs().map(|d| d.config_dir().join("config.toml"))
    }

    /// Load configuration from a specific path. Missing files yield
    /// `Config::default()`; unreadable or malformed files fail with context.
    pub fn load_from(path: &Path) -> crate::Result<Config> {
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Config::default()),
            Err(e) => {
                return Err(anyhow::Error::new(e)
                    .context(format!(
                        "Failed to read configuration file {}",
                        crate::ui::terminal_safe_path(path)
                    ))
                    .into());
            }
        };
        let cfg = toml::from_str::<Config>(&raw).with_context(|| {
            format!(
                "Failed to parse configuration file {}",
                crate::ui::terminal_safe_path(path)
            )
        })?;
        Ok(cfg)
    }

    /// Load configuration from [`Self::config_path`], returning defaults when
    /// no config directory can be determined or the file does not exist.
    pub fn load() -> crate::Result<Config> {
        let Some(path) = Self::config_path() else {
            return Ok(Config::default());
        };
        Self::load_from(&path)
    }
}

/// Transcription engine selection in `config.toml`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ConfigEngine {
    Whisper,
    VoxtralCloud,
    Cloud,
    Auto,
}

/// Cloud provider of `engine = "cloud"` in `config.toml`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ConfigCloudProvider {
    Mistral,
    Openrouter,
}

/// Whisper GPU backend selection in `config.toml`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum ConfigGpuBackend {
    Auto,
    Cpu,
    Cuda,
    Hip,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub models_dir: Option<PathBuf>,
    pub plugins_dir: Option<PathBuf>,
    pub engine: Option<ConfigEngine>,
    pub gpu_backend: Option<ConfigGpuBackend>,
    pub language: Option<String>,
    pub voxtral_model: Option<String>,
    /// Provider of `engine = "cloud"` (default `mistral`).
    pub provider: Option<ConfigCloudProvider>,
    /// Model id of `engine = "cloud"`. It belongs to `provider`: a run
    /// with another provider on the command line does not use it.
    pub model: Option<String>,
    /// Opt-in text cleanup rules (`[cleanup]` table). Absent: transcripts
    /// stay raw.
    pub cleanup: Option<CleanupConfig>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    /// Serializes tests that mutate process environment variables.
    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    #[test]
    fn test_models_dir_agrees_with_canonical_resolver() {
        // F-02 regression guard: the downloader's directory
        // (ConfigService::models_dir) and model discovery
        // (models_dir_path) must resolve the same path in every build mode.
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        assert_eq!(
            ConfigService::models_dir(None),
            Some(crate::models_dir_path())
        );
    }

    #[test]
    fn test_models_dir_env_and_cfg_overrides() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let key = ConfigService::ENV_MODELS_DIR;
        let saved = env::var(key).ok();
        let cfg = Config {
            models_dir: Some(PathBuf::from("/cfg/models")),
            ..Default::default()
        };

        // The Config override applies when the env var is unset.
        unsafe { env::remove_var(key) };
        assert_eq!(
            ConfigService::models_dir(Some(&cfg)),
            Some(PathBuf::from("/cfg/models"))
        );

        // The env var wins over the Config override, for both entry points.
        unsafe { env::set_var(key, "/env/models") };
        assert_eq!(
            ConfigService::models_dir(Some(&cfg)),
            Some(PathBuf::from("/env/models"))
        );
        assert_eq!(
            ConfigService::models_dir(None),
            Some(PathBuf::from("/env/models"))
        );

        match saved {
            Some(v) => unsafe { env::set_var(key, v) },
            None => unsafe { env::remove_var(key) },
        }
    }

    #[test]
    fn test_load_from_missing_file_returns_default() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = ConfigService::load_from(&dir.path().join("missing.toml")).unwrap();
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn test_load_from_parses_all_fields() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            r#"
models_dir = "/models"
plugins_dir = "/plugins"
engine = "auto"
gpu_backend = "cpu"
language = "de"
voxtral_model = "voxtral-mini-latest"
provider = "openrouter"
model = "openai/whisper-large-v3-turbo"

[cleanup]
presets = ["control-tokens", "audio-events"]

[[cleanup.rule]]
models = ["fish-audio/*", "openai/whisper-?"]
pattern = "(\\w+)-(\\w+)"
replace = "$2 $1"

[[cleanup.rule]]
pattern = "um,? "
"#,
        )
        .unwrap();

        let cfg = ConfigService::load_from(&path).unwrap();
        assert_eq!(cfg.models_dir, Some(PathBuf::from("/models")));
        assert_eq!(cfg.plugins_dir, Some(PathBuf::from("/plugins")));
        assert_eq!(cfg.engine, Some(ConfigEngine::Auto));
        assert_eq!(cfg.gpu_backend, Some(ConfigGpuBackend::Cpu));
        assert_eq!(cfg.language.as_deref(), Some("de"));
        assert_eq!(cfg.voxtral_model.as_deref(), Some("voxtral-mini-latest"));
        assert_eq!(cfg.provider, Some(ConfigCloudProvider::Openrouter));
        assert_eq!(cfg.model.as_deref(), Some("openai/whisper-large-v3-turbo"));
        let cleanup = cfg.cleanup.expect("cleanup table");
        assert_eq!(cleanup.presets, ["control-tokens", "audio-events"]);
        assert_eq!(cleanup.rule.len(), 2);
        assert_eq!(cleanup.rule[0].models, ["fish-audio/*", "openai/whisper-?"]);
        assert_eq!(cleanup.rule[0].pattern, r"(\w+)-(\w+)");
        assert_eq!(cleanup.rule[0].replace, "$2 $1");
        assert!(cleanup.rule[1].models.is_empty());
        assert_eq!(cleanup.rule[1].pattern, "um,? ");
        assert_eq!(cleanup.rule[1].replace, "");
    }

    #[test]
    fn test_load_from_rejects_unknown_keys_in_the_cleanup_table() {
        let dir = tempfile::tempdir().unwrap();
        for (name, body) in [
            ("table.toml", "[cleanup]\npreset = [\"control-tokens\"]\n"),
            (
                "rule.toml",
                "[[cleanup.rule]]\npattern = \"x\"\nmodel = \"a\"\n",
            ),
            ("no_pattern.toml", "[[cleanup.rule]]\nreplace = \"x\"\n"),
        ] {
            let path = dir.path().join(name);
            std::fs::write(&path, body).unwrap();
            assert!(ConfigService::load_from(&path).is_err(), "{name}");
        }
    }

    #[test]
    fn test_load_from_rejects_unknown_field_and_invalid_enum() {
        let dir = tempfile::tempdir().unwrap();
        let unknown = dir.path().join("unknown.toml");
        std::fs::write(&unknown, "unknown_key = true\n").unwrap();
        assert!(ConfigService::load_from(&unknown).is_err());

        let bad_enum = dir.path().join("bad_enum.toml");
        std::fs::write(&bad_enum, "engine = \"gpt\"\n").unwrap();
        assert!(ConfigService::load_from(&bad_enum).is_err());

        let bad_provider = dir.path().join("bad_provider.toml");
        std::fs::write(&bad_provider, "provider = \"openai\"\n").unwrap();
        assert!(ConfigService::load_from(&bad_provider).is_err());
    }

    #[test]
    fn test_load_respects_env_config_override() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let key = ConfigService::ENV_CONFIG;
        let saved = env::var_os(key);

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("custom.toml");
        std::fs::write(&path, "engine = \"voxtral-cloud\"\ngpu_backend = \"hip\"\n").unwrap();

        unsafe { env::set_var(key, &path) };
        let cfg = ConfigService::load().unwrap();
        assert_eq!(cfg.engine, Some(ConfigEngine::VoxtralCloud));
        assert_eq!(cfg.gpu_backend, Some(ConfigGpuBackend::Hip));

        match saved {
            Some(v) => unsafe { env::set_var(key, v) },
            None => unsafe { env::remove_var(key) },
        }
    }
}
