// SPDX-License-Identifier: MIT

//! Provider presets of the cloud engine: the endpoint, where the API key
//! comes from, the extra form fields a request needs, and the names shown in
//! messages.

use std::env;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::anyhow;

use super::{ENV_CLOUD_OK, cloud_consent_given, keyring};
use crate::prelude::*;

/// A cloud transcription provider.
#[derive(Debug)]
pub struct CloudProvider {
    /// Short id: the keyring user name and the `polyscribe key` argument.
    pub id: &'static str,
    /// Provider name in messages ("Mistral").
    pub name: &'static str,
    /// The `--engine` value that selects this provider, named in errors.
    pub engine: &'static str,
    /// Base URL of the API, `https://` followed by the host.
    pub api_base: &'static str,
    /// Path of the transcription endpoint below `api_base`.
    pub transcriptions_path: &'static str,
    /// Model id used when none is configured.
    pub default_model: &'static str,
    /// Environment variable that holds the API key.
    pub env_api_key: &'static str,
    /// Environment variable that overrides the token file path.
    pub env_token_file: &'static str,
    /// File name of the token file in the polyscribe config directory.
    pub token_file_name: &'static str,
    /// Where users create an API key.
    pub key_url: &'static str,
    /// Form fields sent with every upload besides model, language and file.
    pub extra_fields: &'static [(&'static str, &'static str)],
    /// The API answers some models' requests with HTTP 400 when they carry
    /// `extra_fields` (models without timestamps). Then the chunk is sent
    /// once more without them, and so is the rest of the run.
    pub extra_fields_optional: bool,
    /// The API routes to models of other providers: the upload warning names
    /// the upstream provider (the model id prefix) as well.
    pub routes_to_model_providers: bool,
    /// A cheap authenticated GET below `api_base` that answers 401 or 403 for
    /// a bad key; `polyscribe key set` checks a new key with it.
    pub key_check_path: &'static str,
    /// Turns the JSON answer of `key_check_path` into a short note on the
    /// key's limits, for providers that report them.
    pub key_check_note: Option<fn(&serde_json::Value) -> Option<String>>,
    /// Length of one upload window in seconds. A longer window needs fewer
    /// requests (OpenRouter's free models are limited per request), a
    /// shorter one keeps each upload small. A 16 kHz mono PCM16 WAV is
    /// 32 000 bytes per second, so this also sets the request size.
    pub window_secs: u32,
}

/// Mistral's Audio Transcriptions API (Voxtral). The default model is a
/// file-transcription Voxtral model from the API docs (the page lists
/// `voxtral-mini-transcribe-3` and `voxtral-small-transcribe-3`).
///
/// Sources (checked 2026, see the project report for the full list):
/// - https://docs.mistral.ai/studio/audio/speech-to-text/transcribe-files
/// - https://docs.mistral.ai/api/endpoint/audio/transcriptions
/// - https://docs.mistral.ai/studio/audio/specs-and-limits/limits
pub static MISTRAL: CloudProvider = CloudProvider {
    id: "mistral",
    name: "Mistral",
    engine: "voxtral-cloud",
    api_base: "https://api.mistral.ai",
    transcriptions_path: "/v1/audio/transcriptions",
    default_model: "voxtral-mini-transcribe-3",
    env_api_key: "MISTRAL_API_KEY",
    env_token_file: "POLYSCRIBE_MISTRAL_TOKEN_FILE",
    token_file_name: "mistral_token",
    key_url: "https://console.mistral.ai",
    extra_fields: &[("timestamp_granularities", "segment")],
    extra_fields_optional: false,
    routes_to_model_providers: false,
    key_check_path: "/v1/models",
    key_check_note: None,
    window_secs: 30,
};

/// OpenRouter's OpenAI-compatible transcription endpoint, which routes to
/// the transcription models of many providers. The default model returns
/// segment timestamps (`verbose_json` with segment granularity, per the
/// public model list `GET /api/v1/audio/transcriptions/models`).
///
/// Sources (checked 2026-12):
/// - https://openrouter.ai/docs/guides/overview/multimodal/stt
/// - https://openrouter.ai/docs/api_reference/limits
pub static OPENROUTER: CloudProvider = CloudProvider {
    id: "openrouter",
    name: "OpenRouter",
    engine: "cloud (--provider openrouter)",
    api_base: "https://openrouter.ai",
    transcriptions_path: "/api/v1/audio/transcriptions",
    default_model: "openai/whisper-large-v3-turbo",
    env_api_key: "OPENROUTER_API_KEY",
    env_token_file: "POLYSCRIBE_OPENROUTER_TOKEN_FILE",
    token_file_name: "openrouter_token",
    key_url: "https://openrouter.ai/settings/keys",
    extra_fields: &[
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "segment"),
    ],
    extra_fields_optional: true,
    routes_to_model_providers: true,
    key_check_path: "/api/v1/key",
    key_check_note: Some(openrouter_key_note),
    // 9.6 MB of WAV per request, below OpenRouter's 25 MB upload limit.
    window_secs: 300,
};

/// The free-model allowance of an OpenRouter key, from `GET /api/v1/key`
/// (`data.free_model_daily_requests`).
fn openrouter_key_note(answer: &serde_json::Value) -> Option<String> {
    let free = answer.get("data")?.get("free_model_daily_requests")?;
    let remaining = free.get("remaining")?.as_u64()?;
    let limit = free.get("limit")?.as_u64()?;
    Some(format!(
        "free models: {remaining} of {limit} requests left today"
    ))
}

/// Every provider preset, in the order `polyscribe key status` lists them.
pub static PROVIDERS: [&CloudProvider; 2] = [&MISTRAL, &OPENROUTER];

/// The preset with this id.
pub fn provider_by_id(id: &str) -> Option<&'static CloudProvider> {
    PROVIDERS.iter().copied().find(|provider| provider.id == id)
}

impl CloudProvider {
    /// URL of the transcription endpoint.
    pub fn endpoint(&self) -> String {
        format!("{}{}", self.api_base, self.transcriptions_path)
    }

    /// Host of the API, shown in the upload warnings.
    pub fn host(&self) -> &'static str {
        self.api_base.trim_start_matches("https://")
    }

    /// The API key, else an actionable error. The key itself never appears
    /// in an error message.
    pub(super) fn api_key(&self) -> Result<String> {
        match self.find_key()? {
            Some((key, _)) => Ok(key),
            None => Err(anyhow!(
                "No {} API key found. The {} engine needs one (create it at {}): store it with \
                 `polyscribe key set {}`, set {}, or put it in {}.",
                self.name,
                self.engine,
                self.key_url,
                self.id,
                self.env_api_key,
                self.shown_token_file_path()
            )
            .into()),
        }
    }

    /// Where the API key comes from, without the key: the same lookup as
    /// the upload uses.
    pub fn key_source(&self) -> Result<Option<KeySource>> {
        Ok(self.find_key()?.map(|(_, source)| source))
    }

    /// The API key and its source. The environment variable wins, then the
    /// system keyring, then the token file. A keyring that cannot be used
    /// (no session bus, locked, turned off) is skipped with a debug note, so
    /// it never breaks the other two sources.
    fn find_key(&self) -> Result<Option<(String, KeySource)>> {
        if let Ok(key) = env::var(self.env_api_key)
            && !key.trim().is_empty()
        {
            return Ok(Some((
                key.trim().to_string(),
                KeySource::Env(self.env_api_key),
            )));
        }
        match keyring::read(self.id) {
            Ok(Some(key)) => return Ok(Some((key, KeySource::Keyring))),
            Ok(None) => {}
            Err(e) => crate::dlog!(1, "{} API key: keyring skipped: {e}", self.name),
        }
        if let Some(path) = self.token_file_path()
            && let Some(key) = self.read_token_file(&path)?
        {
            return Ok(Some((key, KeySource::TokenFile(path))));
        }
        Ok(None)
    }

    /// Store the API key in the system keyring, replacing an existing one.
    /// The key is trimmed; an empty key is refused.
    pub fn store_key_in_keyring(&self, key: &str) -> Result<()> {
        let key = key.trim();
        if key.is_empty() {
            return Err(anyhow!("The {} API key is empty; nothing was stored.", self.name).into());
        }
        keyring::store(self.id, key).map_err(|e| self.keyring_store_error(&e))
    }

    /// Fails when `store_key_in_keyring` could not work (keyring turned off
    /// or not available), without reading or writing a key.
    pub fn check_keyring_usable(&self) -> Result<()> {
        keyring::usable().map_err(|e| self.keyring_store_error(&e))
    }

    /// The error for a keyring that cannot take the key, with the ways to
    /// provide the key without it. Never contains the key.
    fn keyring_store_error(&self, reason: &keyring::KeyringError) -> crate::Error {
        anyhow!(
            "Cannot store the {} API key in the system keyring: {reason}. Without a keyring, \
             set {} or put the key in {} (chmod 600).",
            self.name,
            self.env_api_key,
            self.shown_token_file_path()
        )
        .into()
    }

    /// Remove the API key from the system keyring. Returns whether one was
    /// stored.
    pub fn remove_key_from_keyring(&self) -> Result<bool> {
        keyring::delete(self.id).map_err(|e| {
            anyhow!(
                "Cannot remove the {} API key from the system keyring: {e}",
                self.name
            )
            .into()
        })
    }

    /// Path of the token file: the override variable, else the token file
    /// name in the polyscribe config directory.
    pub fn token_file_path(&self) -> Option<PathBuf> {
        if let Some(p) = env::var_os(self.env_token_file).filter(|p| !p.is_empty()) {
            return Some(PathBuf::from(p));
        }
        crate::config::ConfigService::project_dirs()
            .map(|d| d.config_dir().join(self.token_file_name))
    }

    /// The token file path for messages, with a placeholder when there is no
    /// config directory.
    fn shown_token_file_path(&self) -> String {
        self.token_file_path()
            .map(|p| crate::ui::terminal_safe_path(&p))
            .unwrap_or_else(|| format!("<config dir>/{}", self.token_file_name))
    }

    /// Read the key from the token file. A missing file is `Ok(None)`; an
    /// unreadable file is an error that names the path but never the content.
    /// On Unix a file readable by group or others is reported on stderr once.
    fn read_token_file(&self, path: &Path) -> Result<Option<String>> {
        let raw = match std::fs::read_to_string(path) {
            Ok(raw) => raw,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(anyhow!(
                    "Cannot read the {} token file {}: {}",
                    self.name,
                    path.display(),
                    e.kind()
                )
                .into());
            }
        };
        #[cfg(unix)]
        warn_if_loose_token_file_permissions(path);
        let key = raw.trim();
        Ok((!key.is_empty()).then(|| key.to_string()))
    }

    /// Whether a token file is configured: the file at the token-file path
    /// (including the override variable) exists, is readable, and holds a
    /// non-empty key after trimming. The content is never logged or
    /// returned. The API key variable alone does NOT count here: other tools
    /// set it too, and `--engine auto` must not upload audio because of it.
    pub fn token_file_configured(&self) -> bool {
        match self.token_file_path() {
            Some(path) => matches!(self.read_token_file(&path), Ok(Some(_))),
            None => false,
        }
    }

    /// One-line notice for `--engine auto` when it resolved to the cloud: the
    /// token file was found and audio will be uploaded; `--engine whisper`
    /// stays local. Suppressed by the same consent as the upload warning
    /// (`--yes` or `POLYSCRIBE_CLOUD_OK=1`), shown at most once per run.
    pub fn warn_auto_cloud_once(&self) {
        if cloud_consent_given() {
            return;
        }
        if AUTO_CLOUD_WARNED.swap(true, Ordering::SeqCst) {
            return;
        }
        crate::ui::warn(format!(
            "--engine auto: found the {name} token file {shown}; audio will be uploaded to the \
             {name} cloud API ({host}). Use --engine whisper to transcribe locally. \
             Suppress this warning with --yes or {ENV_CLOUD_OK}=1.",
            name = self.name,
            shown = self.shown_token_file_path(),
            host = self.host(),
        ));
    }
}

/// Where an API key was found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeySource {
    /// The provider's environment variable (its name).
    Env(&'static str),
    /// The system keyring.
    Keyring,
    /// The token file at this path.
    TokenFile(PathBuf),
}

static AUTO_CLOUD_WARNED: AtomicBool = AtomicBool::new(false);

/// Warn once per process when the token file is readable by group/others.
/// Shared by every token-file read, so the warning is never printed twice
/// (for example when `token_file_configured` and `api_key` both look).
#[cfg(unix)]
fn warn_if_loose_token_file_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    if let Ok(meta) = std::fs::metadata(path)
        && meta.permissions().mode() & 0o077 != 0
        && !LOOSE_TOKEN_FILE_WARNED.swap(true, Ordering::SeqCst)
    {
        eprintln!(
            "warning: {} is readable by other users; restrict it with `chmod 600`.",
            path.display()
        );
    }
}

#[cfg(unix)]
static LOOSE_TOKEN_FILE_WARNED: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cloud::ENV_LOCK;
    use std::sync::Mutex;

    #[test]
    fn test_window_lengths_per_provider() {
        assert_eq!(MISTRAL.window_secs, 30);
        assert_eq!(OPENROUTER.window_secs, 300);
        // 44-byte WAV header plus 16 kHz mono PCM16 (32 000 bytes per second).
        let wav_bytes = 44 + OPENROUTER.window_secs as usize * 32_000;
        assert!(wav_bytes < 25 * 1024 * 1024, "{wav_bytes}");
    }

    #[test]
    fn test_missing_api_key_is_a_clear_error() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old = env::var(MISTRAL.env_api_key).ok();
        let old_file = env::var_os(MISTRAL.env_token_file);
        let dir = tempfile::tempdir().unwrap();
        unsafe { env::remove_var(MISTRAL.env_api_key) };
        unsafe { env::set_var(MISTRAL.env_token_file, dir.path().join("absent")) };
        let err = MISTRAL.api_key().unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("MISTRAL_API_KEY"), "{msg}");
        assert!(msg.contains("absent"), "{msg}");
        assert!(msg.contains("polyscribe key set mistral"), "{msg}");
        match old {
            Some(v) => unsafe { env::set_var(MISTRAL.env_api_key, v) },
            None => unsafe { env::remove_var(MISTRAL.env_api_key) },
        }
        match old_file {
            Some(v) => unsafe { env::set_var(MISTRAL.env_token_file, v) },
            None => unsafe { env::remove_var(MISTRAL.env_token_file) },
        }
    }

    #[test]
    fn test_key_comes_from_the_token_file_and_env_wins() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old = env::var(MISTRAL.env_api_key).ok();
        let old_file = env::var_os(MISTRAL.env_token_file);
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mistral_token");
        std::fs::write(&file, "  file-secret-key \n").unwrap();
        unsafe { env::set_var(MISTRAL.env_token_file, &file) };
        unsafe { env::remove_var(MISTRAL.env_api_key) };
        assert_eq!(MISTRAL.api_key().unwrap(), "file-secret-key");
        unsafe { env::set_var(MISTRAL.env_api_key, "env-secret-key") };
        assert_eq!(MISTRAL.api_key().unwrap(), "env-secret-key");
        // An empty file counts as no key, and the error does not leak content.
        unsafe { env::remove_var(MISTRAL.env_api_key) };
        std::fs::write(&file, "\n").unwrap();
        let msg = format!("{:#}", MISTRAL.api_key().unwrap_err());
        assert!(msg.contains("No Mistral API key"), "{msg}");
        match old {
            Some(v) => unsafe { env::set_var(MISTRAL.env_api_key, v) },
            None => unsafe { env::remove_var(MISTRAL.env_api_key) },
        }
        match old_file {
            Some(v) => unsafe { env::set_var(MISTRAL.env_token_file, v) },
            None => unsafe { env::remove_var(MISTRAL.env_token_file) },
        }
    }

    #[test]
    fn test_token_file_configured() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old_key = env::var(MISTRAL.env_api_key).ok();
        let old_file = env::var_os(MISTRAL.env_token_file);
        // Always point the override at the temp dir, so the real token file
        // of this machine is never read.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mistral_token");

        // No file at all -> false.
        unsafe { env::set_var(MISTRAL.env_token_file, dir.path().join("absent")) };
        assert!(!MISTRAL.token_file_configured());

        // MISTRAL_API_KEY set but no token file -> still false: the env var
        // alone must not activate the cloud in `auto`.
        unsafe { env::set_var(MISTRAL.env_api_key, "env-only-key") };
        assert!(!MISTRAL.token_file_configured());

        // Empty / whitespace-only file -> false.
        std::fs::write(&file, "  \n\t ").unwrap();
        unsafe { env::set_var(MISTRAL.env_token_file, &file) };
        assert!(!MISTRAL.token_file_configured());

        // Unreadable file -> false (skipped as root, where mode bits are not
        // enforced).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if unsafe { libc::geteuid() } != 0 {
                std::fs::write(&file, "some-key").unwrap();
                std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
                assert!(!MISTRAL.token_file_configured());
                std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
            }
        }

        // A non-empty key -> true.
        std::fs::write(&file, "  file-key \n").unwrap();
        assert!(MISTRAL.token_file_configured());

        match old_key {
            Some(v) => unsafe { env::set_var(MISTRAL.env_api_key, v) },
            None => unsafe { env::remove_var(MISTRAL.env_api_key) },
        }
        match old_file {
            Some(v) => unsafe { env::set_var(MISTRAL.env_token_file, v) },
            None => unsafe { env::remove_var(MISTRAL.env_token_file) },
        }
    }

    #[test]
    fn test_key_order_is_env_then_keyring_then_token_file() {
        // Unit tests run against the in-memory mock keyring, never the
        // keyring of this machine.
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old_key = env::var(MISTRAL.env_api_key).ok();
        let old_file = env::var_os(MISTRAL.env_token_file);
        let old_off = env::var_os(keyring::ENV_NO_KEYRING);
        unsafe { env::remove_var(keyring::ENV_NO_KEYRING) };
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mistral_token");
        std::fs::write(&file, "file-key\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        unsafe { env::set_var(MISTRAL.env_token_file, &file) };
        unsafe { env::set_var(MISTRAL.env_api_key, "env-key") };
        MISTRAL.store_key_in_keyring("  keyring-key \n").unwrap();

        assert_eq!(MISTRAL.api_key().unwrap(), "env-key");
        assert_eq!(
            MISTRAL.key_source().unwrap(),
            Some(KeySource::Env("MISTRAL_API_KEY"))
        );

        unsafe { env::remove_var(MISTRAL.env_api_key) };
        assert_eq!(MISTRAL.api_key().unwrap(), "keyring-key");
        assert_eq!(MISTRAL.key_source().unwrap(), Some(KeySource::Keyring));

        // The opt-out skips the keyring and refuses writes.
        unsafe { env::set_var(keyring::ENV_NO_KEYRING, "1") };
        assert_eq!(MISTRAL.api_key().unwrap(), "file-key");
        let msg = format!("{:#}", MISTRAL.store_key_in_keyring("other").unwrap_err());
        assert!(msg.contains("POLYSCRIBE_NO_KEYRING"), "{msg}");
        assert!(!msg.contains("other"), "{msg}");
        assert!(msg.contains("MISTRAL_API_KEY"), "{msg}");
        assert!(msg.contains("mistral_token"), "{msg}");
        assert!(msg.contains("chmod 600"), "{msg}");
        let check = format!("{:#}", MISTRAL.check_keyring_usable().unwrap_err());
        assert!(check.contains("MISTRAL_API_KEY"), "{check}");
        unsafe { env::remove_var(keyring::ENV_NO_KEYRING) };

        assert!(MISTRAL.remove_key_from_keyring().unwrap());
        assert!(!MISTRAL.remove_key_from_keyring().unwrap());
        assert_eq!(MISTRAL.api_key().unwrap(), "file-key");
        assert_eq!(
            MISTRAL.key_source().unwrap(),
            Some(KeySource::TokenFile(file.clone()))
        );

        // An empty key is refused and stores nothing.
        assert!(MISTRAL.store_key_in_keyring(" \n").is_err());
        assert_eq!(
            MISTRAL.key_source().unwrap(),
            Some(KeySource::TokenFile(file))
        );

        match old_key {
            Some(v) => unsafe { env::set_var(MISTRAL.env_api_key, v) },
            None => unsafe { env::remove_var(MISTRAL.env_api_key) },
        }
        match old_file {
            Some(v) => unsafe { env::set_var(MISTRAL.env_token_file, v) },
            None => unsafe { env::remove_var(MISTRAL.env_token_file) },
        }
        if let Some(v) = old_off {
            unsafe { env::set_var(keyring::ENV_NO_KEYRING, v) };
        }
    }

    #[test]
    fn test_openrouter_has_its_own_keyring_entry() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let saved: Vec<_> = [
            MISTRAL.env_api_key,
            MISTRAL.env_token_file,
            OPENROUTER.env_api_key,
            OPENROUTER.env_token_file,
            keyring::ENV_NO_KEYRING,
        ]
        .into_iter()
        .map(|name| (name, env::var_os(name)))
        .collect();
        let dir = tempfile::tempdir().unwrap();
        for (name, _) in &saved {
            unsafe { env::remove_var(name) };
        }
        unsafe { env::set_var(MISTRAL.env_token_file, dir.path().join("absent_m")) };
        unsafe { env::set_var(OPENROUTER.env_token_file, dir.path().join("absent_o")) };
        // Leftovers of other tests in the shared mock store.
        let _ = MISTRAL.remove_key_from_keyring();
        let _ = OPENROUTER.remove_key_from_keyring();

        OPENROUTER.store_key_in_keyring("sk-or-test").unwrap();
        assert_eq!(OPENROUTER.key_source().unwrap(), Some(KeySource::Keyring));
        assert_eq!(OPENROUTER.api_key().unwrap(), "sk-or-test");
        assert_eq!(MISTRAL.key_source().unwrap(), None);
        assert!(!MISTRAL.remove_key_from_keyring().unwrap());

        unsafe { env::set_var(OPENROUTER.env_api_key, "env-or") };
        assert_eq!(
            OPENROUTER.key_source().unwrap(),
            Some(KeySource::Env("OPENROUTER_API_KEY"))
        );
        unsafe { env::remove_var(OPENROUTER.env_api_key) };

        assert!(OPENROUTER.remove_key_from_keyring().unwrap());
        assert!(!OPENROUTER.remove_key_from_keyring().unwrap());
        assert_eq!(OPENROUTER.key_source().unwrap(), None);

        for (name, value) in saved {
            match value {
                Some(v) => unsafe { env::set_var(name, v) },
                None => unsafe { env::remove_var(name) },
            }
        }
    }
}
