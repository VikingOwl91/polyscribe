// SPDX-License-Identifier: MIT

//! Cloud transcription engine: uploads audio to a hosted transcription API
//! (`POST .../v1/audio/transcriptions`, multipart with segment timestamps).
//! What differs between the services it talks to (endpoint, API key source,
//! extra form fields, the names in messages) is a [`CloudProvider`] preset:
//! [`MISTRAL`] (Voxtral) and [`OPENROUTER`].
//!
//! The audio is decoded locally in windows (the same `chunked` module the
//! whisper pipeline uses), every window is encoded as a small WAV file and
//! uploaded as one multipart request, and the segment timestamps of the
//! response are shifted by the window's position in the recording. Chunking
//! keeps long recordings below the per-request limits of the APIs. The
//! window length is a property of the provider preset: 30 s (about 1 MB of
//! WAV) for Mistral, 300 s for OpenRouter.
//!
//! Privacy: this engine is pure opt-in and there is no automatic fallback
//! from a local engine to this one. The API key is read from the provider's
//! environment variable, then from the system keyring, then from the
//! provider's token file in the polyscribe config directory. It is never
//! stored in the
//! backend (so `Debug` cannot leak it), never logged, and never written to
//! files or cache keys; error messages scrub it from response bodies. Before
//! the first upload of a run a one-line warning is written to stderr
//! (suppressible with `--yes` or `POLYSCRIBE_CLOUD_OK=1`).

mod keyring;
mod provider;

pub use keyring::{ENV_NO_KEYRING, KeyringError};
pub use provider::{CloudProvider, KeySource, MISTRAL, OPENROUTER, PROVIDERS, provider_by_id};

use std::env;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, anyhow};
use reqwest::blocking::{Client, multipart};
use reqwest::header::HeaderMap;
use serde::Deserialize;

use crate::OutputEntry;
use crate::backend::{BackendKind, TranscribeBackend};
use crate::chunked::{AudioWindow, ChunkConfig, ChunkedAudio, WHISPER_SAMPLE_RATE};
use crate::prelude::*;

/// Environment variable that suppresses the one-time cloud warning.
pub const ENV_CLOUD_OK: &str = "POLYSCRIBE_CLOUD_OK";

/// Per-request timeout: a chunk can take a while under server load.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// How often a failed request is retried (in addition to the first attempt).
const MAX_RETRIES: u32 = 3;
/// Backoff base for retries; the wait doubles per attempt up to `RETRY_CAP`.
const RETRY_BASE: Duration = Duration::from_secs(2);
const RETRY_CAP: Duration = Duration::from_secs(30);
/// Longest rate-limit reset a 429 is waited out for: a little over one
/// minute covers a per-minute window (OpenRouter's free models allow 20
/// requests per minute). A later reset, such as a daily limit, fails at once.
const RATE_LIMIT_WAIT_CAP: Duration = Duration::from_secs(65);
/// Added to a rate-limit hint so the retry lands after the reset, not on it.
const RATE_LIMIT_MARGIN: Duration = Duration::from_millis(500);

/// How long a 429 asks the client to wait: `Retry-After` as integer seconds
/// (the HTTP-date form is ignored), else `X-RateLimit-Reset` (Unix epoch in
/// milliseconds, as OpenRouter sends it) minus `now`, never negative.
/// Unparseable headers count as absent.
fn rate_limit_wait(headers: &HeaderMap, now: SystemTime) -> Option<Duration> {
    let text = |name: &str| headers.get(name)?.to_str().ok().map(str::trim);
    if let Some(secs) = text("retry-after").and_then(|v| v.parse::<u64>().ok()) {
        return Some(Duration::from_secs(secs));
    }
    let reset_ms = text("x-ratelimit-reset").and_then(|v| v.parse::<u64>().ok())?;
    let now_ms = now.duration_since(UNIX_EPOCH).ok()?.as_millis();
    let wait_ms = u128::from(reset_ms).saturating_sub(now_ms);
    Some(Duration::from_millis(u64::try_from(wait_ms).ok()?))
}

/// Serializes tests that mutate process environment variables (the
/// provider tests share it).
#[cfg(test)]
static ENV_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();

/// A transcription backend that uploads audio to a cloud API.
///
/// The API key is deliberately not a field: it is read from the environment
/// per transcription run, so no `Debug`/`Display` output of this struct can
/// contain it.
#[derive(Debug)]
pub struct CloudBackend {
    provider: &'static CloudProvider,
    model: String,
    endpoint: String,
    client: Client,
    retry_base: Duration,
    /// Set after the API refused the provider's optional extra fields once;
    /// later chunks are sent without them.
    extra_fields_dropped: AtomicBool,
}

impl CloudBackend {
    /// A backend for the provider's public endpoint with the given model id.
    pub fn new(provider: &'static CloudProvider, model: impl Into<String>) -> Result<Self> {
        Self::with_endpoint(provider, model, provider.endpoint())
    }

    /// A backend for a custom endpoint (used by the tests to point at a local
    /// mock server).
    pub fn with_endpoint(
        provider: &'static CloudProvider,
        model: impl Into<String>,
        endpoint: impl Into<String>,
    ) -> Result<Self> {
        let client = Client::builder()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .map_err(|e| {
                anyhow!(
                    "Failed to build the HTTP client for the {} API: {e}",
                    provider.name
                )
            })?;
        Ok(Self {
            provider,
            model: model.into(),
            endpoint: endpoint.into(),
            client,
            retry_base: RETRY_BASE,
            extra_fields_dropped: AtomicBool::new(false),
        })
    }

    /// Upload one audio chunk and return the parsed response.
    ///
    /// Retries only on HTTP 429 and 5xx, at most `MAX_RETRIES` times, with
    /// exponential backoff. A 429 that names its reset (see
    /// `rate_limit_wait`) is waited out when that is within
    /// `RATE_LIMIT_WAIT_CAP` and fails at once otherwise. Any other 4xx
    /// fails immediately. The API key is
    /// only ever sent as the `Authorization: Bearer` header and is scrubbed
    /// from every response body that reaches an error message.
    fn upload_chunk(
        &self,
        api_key: &str,
        bytes: &[u8],
        file_name: &str,
        language: Option<&str>,
    ) -> Result<TranscriptionResponse> {
        let mut attempt = 0u32;
        loop {
            attempt += 1;
            let mut form = multipart::Form::new().text("model", self.model.clone());
            let send_extra_fields = !self.extra_fields_dropped.load(Ordering::SeqCst);
            if send_extra_fields {
                for (name, value) in self.provider.extra_fields {
                    form = form.text(*name, *value);
                }
            }
            if let Some(lang) = language {
                form = form.text("language", lang.to_string());
            }
            let part = multipart::Part::bytes(bytes.to_vec())
                .file_name(file_name.to_string())
                .mime_str("audio/wav")
                .map_err(|e| anyhow!("Failed to build the audio upload part: {e}"))?;
            let form = form.part("file", part);

            let resp = self
                .client
                .post(&self.endpoint)
                .bearer_auth(api_key)
                .multipart(form)
                .send()
                .with_context(|| {
                    format!(
                        "Failed to send the transcription request to {}",
                        self.endpoint
                    )
                })?;
            let status = resp.status();
            let rate_limit = (status.as_u16() == 429)
                .then(|| rate_limit_wait(resp.headers(), SystemTime::now()))
                .flatten();
            let body = resp.text().unwrap_or_default();

            if status.is_success() {
                let parsed =
                    serde_json::from_str::<TranscriptionResponse>(&body).with_context(|| {
                        format!(
                            "The transcription response is not valid JSON (HTTP {}): {}",
                            status.as_u16(),
                            scrub(&body, api_key)
                        )
                    });
                return Ok(parsed?);
            }

            let message = format!(
                "{} API error: HTTP {} {}",
                self.provider.name,
                status.as_u16(),
                scrub(&body, api_key)
            );
            if status.as_u16() == 400
                && send_extra_fields
                && self.provider.extra_fields_optional
                && !self.provider.extra_fields.is_empty()
            {
                // Models without timestamps refuse the timestamp fields; the
                // transcript then gets the chunk bounds as its times.
                self.extra_fields_dropped.store(true, Ordering::SeqCst);
                crate::dlog!(1, "{message}");
                crate::ui::warn(format!(
                    "{} refused the timestamp fields for model {} (HTTP 400). Sending the \
                     remaining audio without them: each chunk becomes one entry with the \
                     chunk bounds as its times.",
                    self.provider.name, self.model
                ));
                attempt = 0;
                continue;
            }
            if let Some(wait) = rate_limit
                && wait > RATE_LIMIT_WAIT_CAP
            {
                let minutes = wait.as_secs().div_ceil(60);
                return Err(anyhow!(
                    "{message}; the rate limit resets in about {minutes} minutes; \
                     not waiting that long"
                )
                .into());
            }
            let retryable = status.as_u16() == 429 || status.is_server_error();
            if retryable && attempt <= MAX_RETRIES {
                let backoff = match rate_limit {
                    Some(wait) => wait + RATE_LIMIT_MARGIN,
                    None => (self.retry_base * 2u32.pow(attempt - 1)).min(RETRY_CAP),
                };
                crate::dlog!(
                    1,
                    "{}; retrying in {:?} (attempt {}/{})",
                    message,
                    backoff,
                    attempt,
                    MAX_RETRIES
                );
                std::thread::sleep(backoff);
                continue;
            }
            if retryable {
                return Err(
                    anyhow!("{message} (after {attempt} attempts, no further retry)").into(),
                );
            }
            return Err(anyhow!("{message}").into());
        }
    }
}

impl TranscribeBackend for CloudBackend {
    /// The cloud engine does no local GPU compute. `BackendKind` has no cloud
    /// variant (it describes the whisper backends), so this reports `Cpu` as
    /// the local-compute placeholder; the CLI reports the engine separately.
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn transcribe(
        &mut self,
        audio_path: &Path,
        speaker: &str,
        language: Option<&str>,
        _gpu_layers: Option<u32>,
        progress: Option<&(dyn Fn(i32) + Send + Sync)>,
    ) -> Result<Vec<OutputEntry>> {
        let api_key = self.provider.api_key()?;
        warn_cloud_upload_once(self.provider, &self.model);

        let report = |p: i32| {
            if let Some(cb) = progress {
                cb(p);
            }
        };
        report(0);

        // The same windowed decoder the whisper pipeline uses: bounded memory,
        // and one upload per window, as long as the provider preset says.
        let config = ChunkConfig {
            window_samples: self.provider.window_secs as usize * WHISPER_SAMPLE_RATE as usize,
            ..ChunkConfig::default()
        };
        let mut windows = ChunkedAudio::new(audio_path, config)?;
        let mut entries: Vec<OutputEntry> = Vec::new();
        let mut done = 0u64;
        loop {
            let Some(window) = windows.next_window()? else {
                break;
            };
            done += 1;
            let wav = encode_wav_pcm16(&window.samples, WHISPER_SAMPLE_RATE);
            let file_name = format!("chunk_{done:04}.wav");
            let response = self.upload_chunk(&api_key, &wav, &file_name, language)?;
            crate::dlog!(1, "chunk {done}: detected language {:?}", response.language);
            entries.extend(map_response(&response, &window, speaker));
            report(((5 + done * 10).min(95)) as i32);
            // The windows do not overlap on this path: every sample is
            // uploaded exactly once.
            windows.seek_to(window.start_sample + window.samples.len() as u64);
        }
        if done == 0 {
            return Err(anyhow!(
                "The input contains no audio samples: {}",
                audio_path.display()
            )
            .into());
        }
        report(100);
        Ok(entries)
    }
}

/// Whether the user already consented to cloud uploads (`--yes` or
/// `POLYSCRIBE_CLOUD_OK=1`).
fn cloud_consent_given() -> bool {
    CLOUD_CONSENT.load(Ordering::SeqCst) || env::var(ENV_CLOUD_OK).is_ok_and(|v| v == "1")
}

static CLOUD_CONSENT: AtomicBool = AtomicBool::new(false);
static CLOUD_WARNED: AtomicBool = AtomicBool::new(false);

/// Record that the user consented to cloud uploads already (CLI `--yes`).
pub fn set_cloud_consent(granted: bool) {
    CLOUD_CONSENT.store(granted, Ordering::SeqCst);
}

/// Write the one-line data-protection warning before the first upload of a
/// run, unless it was suppressed.
fn warn_cloud_upload_once(provider: &CloudProvider, model: &str) {
    if cloud_consent_given() {
        return;
    }
    if CLOUD_WARNED.swap(true, Ordering::SeqCst) {
        return;
    }
    crate::ui::warn(upload_warning(provider, model));
}

/// The upload warning. A routing provider passes the audio on to the
/// provider of the model, named by the model id prefix (`fish-audio/...`).
fn upload_warning(provider: &CloudProvider, model: &str) -> String {
    let forwarded = if provider.routes_to_model_providers {
        let upstream = model
            .split_once('/')
            .map(|(prefix, _)| prefix)
            .filter(|prefix| !prefix.is_empty())
            .unwrap_or("the provider of the model");
        format!(", which passes it on to {upstream},")
    } else {
        String::new()
    };
    format!(
        "Uploading audio to the {} cloud API ({}){forwarded} for transcription. \
         Suppress this warning with --yes or {ENV_CLOUD_OK}=1.",
        provider.name,
        provider.host()
    )
}

/// The response of `POST /v1/audio/transcriptions`. Only the fields PolyScribe
/// uses are modeled; unknown fields are ignored.
#[derive(Debug, Deserialize)]
struct TranscriptionResponse {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    segments: Vec<TranscriptionSegment>,
    #[serde(default)]
    language: Option<String>,
}

/// One segment of the transcript, with its times in seconds relative to the
/// uploaded chunk.
#[derive(Debug, Deserialize)]
struct TranscriptionSegment {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    end: Option<f64>,
    // Present in the API response when `diarize` is set; PolyScribe attaches
    // its own speaker label, so it is not read. Modeled for documentation.
    #[serde(default)]
    #[allow(dead_code)]
    speaker_id: Option<String>,
}

/// Remove model control tokens such as `<|speaker:0|>` or `<|endoftext|>`.
///
/// A token is `<|`, then text without whitespace and without another `<|`,
/// then `|>`; the text may be empty. Anything else (bracketed annotations
/// like `[music]`, an unterminated `<|`) stays. Each token is replaced by one
/// space, so it never joins its neighbours. The whitespace is collapsed only
/// when a token was removed, so text without tokens is only trimmed.
///
/// The text is scanned once: after an opener without a closer, the search
/// goes on where its scan stopped.
fn strip_control_tokens(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut removed = false;
    let mut copied = 0;
    let mut from = 0;
    while let Some(found) = text[from..].find("<|") {
        let open = from + found;
        let inner = open + 2;
        match scan_token_inner(&text[inner..]) {
            TokenScan::Closed(len) => {
                out.push_str(&text[copied..open]);
                out.push(' ');
                removed = true;
                copied = inner + len + 2;
                from = copied;
            }
            TokenScan::Broken(len) => from = inner + len,
        }
    }
    out.push_str(&text[copied..]);
    if removed {
        out.split_whitespace().collect::<Vec<_>>().join(" ")
    } else {
        out.trim().to_string()
    }
}

/// How the text after a `<|` ended, as a byte length into that text.
enum TokenScan {
    /// A `|>` follows after this many bytes: the opener starts a token.
    Closed(usize),
    /// Whitespace, a new opener or the end of the text comes first.
    Broken(usize),
}

/// Scan the text after a `<|` up to its `|>`, the first whitespace or the
/// next `<|`. A `<|` whose `|` also starts the closer (`<|>`) is part of
/// the token text.
fn scan_token_inner(inner: &str) -> TokenScan {
    for (i, c) in inner.char_indices() {
        let tail = &inner[i..];
        if tail.starts_with("|>") {
            return TokenScan::Closed(i);
        }
        if c.is_whitespace() || (tail.starts_with("<|") && !tail.starts_with("<|>")) {
            return TokenScan::Broken(i);
        }
    }
    TokenScan::Broken(inner.len())
}

/// Map a chunk response to output entries.
///
/// Segment timestamps of the response are relative to the chunk, so they are
/// shifted by the window's start. When the API delivers no usable segments,
/// the full text becomes one entry with the honest chunk bounds; no times are
/// invented.
fn map_response(
    response: &TranscriptionResponse,
    window: &AudioWindow,
    speaker: &str,
) -> Vec<OutputEntry> {
    let offset = window.start_seconds();
    let mut entries = Vec::new();
    for segment in &response.segments {
        let (Some(start), Some(end), Some(text)) = (&segment.start, &segment.end, &segment.text)
        else {
            continue;
        };
        let text = strip_control_tokens(text);
        if text.is_empty() || !start.is_finite() || !end.is_finite() || end <= start {
            continue;
        }
        entries.push(OutputEntry {
            id: 0,
            speaker: speaker.to_string(),
            start: start + offset,
            end: end + offset,
            text,
        });
    }
    if entries.is_empty()
        && let Some(text) = &response.text
    {
        let text = strip_control_tokens(text);
        if !text.is_empty() {
            entries.push(OutputEntry {
                id: 0,
                speaker: speaker.to_string(),
                start: offset,
                end: window.end_seconds(),
                text,
            });
        }
    }
    entries
}

/// Timeout of the key check of `polyscribe key set`.
const KEY_CHECK_TIMEOUT: Duration = Duration::from_secs(20);

/// What the provider answered to an API key.
#[derive(Debug, PartialEq, Eq)]
pub enum KeyCheck {
    /// Accepted, with a short note on the key's limits when the provider
    /// reports them.
    Accepted(Option<String>),
    /// Refused with this HTTP status (401 or 403).
    Rejected(u16),
}

/// Ask the provider whether it accepts `key`: one authenticated GET of
/// `key_check_path`, no audio and no billable request. An error means the
/// answer was neither (no connection, another HTTP status); its text never
/// contains the key.
pub fn check_key(provider: &CloudProvider, key: &str) -> Result<KeyCheck> {
    check_key_at(
        provider,
        key,
        &format!("{}{}", provider.api_base, provider.key_check_path),
    )
}

fn check_key_at(provider: &CloudProvider, key: &str, url: &str) -> Result<KeyCheck> {
    let client = Client::builder()
        .timeout(KEY_CHECK_TIMEOUT)
        .build()
        .map_err(|e| {
            anyhow!(
                "Failed to build the HTTP client for the {} API: {e}",
                provider.name
            )
        })?;
    let response = client.get(url).bearer_auth(key).send().map_err(|e| {
        anyhow!(
            "could not reach the {} API: {}",
            provider.name,
            scrub(&e.to_string(), key)
        )
    })?;
    let status = response.status();
    if matches!(status.as_u16(), 401 | 403) {
        return Ok(KeyCheck::Rejected(status.as_u16()));
    }
    let body = response.text().unwrap_or_default();
    if !status.is_success() {
        return Err(anyhow!(
            "{} API error: HTTP {} {}",
            provider.name,
            status.as_u16(),
            scrub(&body, key)
        )
        .into());
    }
    let note = provider.key_check_note.and_then(|note| {
        serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|answer| note(&answer))
    });
    Ok(KeyCheck::Accepted(note))
}

/// Replace the API key in a text that is about to be shown in an error
/// message, and truncate the result. Defense in depth: the key should never
/// appear in a response body, but if it ever does, it must not be reported.
fn scrub(text: &str, api_key: &str) -> String {
    let scrubbed = if api_key.is_empty() {
        text.to_string()
    } else {
        text.replace(api_key, "***")
    };
    let mut chars = scrubbed.chars();
    let mut out: String = chars.by_ref().take(500).collect();
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

/// Encode 16 kHz mono f32 PCM as a 16-bit WAV file (in memory).
fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read as _, Write as _};
    use std::net::{TcpListener, TcpStream};
    use std::sync::{Arc, Mutex};

    const TEST_KEY: &str = "test-secret-key-123";

    struct RecordedRequest {
        head: String,
        body: Vec<u8>,
    }

    /// What the mock answers with.
    enum Reply {
        Static(u16, String),
        /// Like `Static`, with extra response header lines ("Name: value").
        WithHeaders(u16, String, Vec<String>),
        /// Answer with the given status and echo the request's Authorization
        /// header in the body (to prove that errors never leak the key).
        EchoAuthHeader(u16),
    }

    /// A minimal HTTP/1.1 mock server on a thread: one canned reply per
    /// incoming connection, every request recorded.
    fn spawn_mock(replies: Vec<Reply>) -> (String, Arc<Mutex<Vec<RecordedRequest>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        std::thread::spawn(move || {
            for reply in replies {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                let request = read_request(&mut stream);
                let (status, body, extra_headers) = match reply {
                    Reply::Static(status, body) => (status, body, Vec::new()),
                    Reply::WithHeaders(status, body, headers) => (status, body, headers),
                    Reply::EchoAuthHeader(status) => {
                        let auth = request
                            .head
                            .lines()
                            .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                            .unwrap_or("")
                            .to_string();
                        (status, auth, Vec::new())
                    }
                };
                recorded.lock().unwrap().push(request);
                let reason = match status {
                    200 => "OK",
                    400 => "Bad Request",
                    401 => "Unauthorized",
                    429 => "Too Many Requests",
                    _ => "Internal Server Error",
                };
                let extra: String = extra_headers.iter().map(|h| format!("{h}\r\n")).collect();
                let response = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).unwrap();
                stream.flush().unwrap();
            }
        });
        (format!("http://{addr}/v1/audio/transcriptions"), requests)
    }

    /// Read one request: headers up to the empty line, then Content-Length
    /// bytes of body.
    fn read_request(stream: &mut TcpStream) -> RecordedRequest {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        loop {
            match stream.read(&mut byte) {
                Ok(0) | Err(_) => break,
                Ok(_) => head.push(byte[0]),
            }
            if head.ends_with(b"\r\n\r\n") || head.len() > 64 * 1024 {
                break;
            }
        }
        let head_text = String::from_utf8_lossy(&head).to_string();
        let content_length = head_text
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .and_then(|v| v.trim().parse::<usize>().ok())
            })
            .unwrap_or(0);
        let mut body = vec![0u8; content_length];
        let mut read = 0;
        while read < content_length {
            match stream.read(&mut body[read..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => read += n,
            }
        }
        body.truncate(read);
        RecordedRequest {
            head: head_text,
            body,
        }
    }

    fn test_backend(endpoint: &str) -> CloudBackend {
        test_backend_for(&MISTRAL, MISTRAL.default_model, endpoint)
    }

    fn test_backend_for(
        provider: &'static CloudProvider,
        model: &str,
        endpoint: &str,
    ) -> CloudBackend {
        let mut backend = CloudBackend::with_endpoint(provider, model, endpoint).unwrap();
        // Keep the retry tests fast.
        backend.retry_base = Duration::from_millis(1);
        backend
    }

    fn ok_body() -> String {
        r#"{"model":"voxtral-mini-transcribe-3","text":" Hello world ","language":"en","segments":[{"type":"transcription_segment","text":" Hello ","start":0.5,"end":1.5,"speaker_id":null},{"type":"transcription_segment","text":"world","start":2.0,"end":3.0,"speaker_id":"S1"}],"usage":{"prompt_audio_seconds":3.0}}"#
            .to_string()
    }

    fn window(start_sample: u64, samples: usize) -> AudioWindow {
        AudioWindow {
            start_sample,
            samples: vec![0.0; samples],
        }
    }

    #[test]
    fn test_success_segments_are_mapped_with_the_chunk_offset() {
        let (endpoint, requests) = spawn_mock(vec![Reply::Static(200, ok_body())]);
        let backend = test_backend(&endpoint);
        let response = backend
            .upload_chunk(TEST_KEY, b"wav-bytes", "chunk_0001.wav", Some("de"))
            .unwrap();
        assert_eq!(response.segments.len(), 2);
        assert_eq!(response.language.as_deref(), Some("en"));

        // The window starts at 30 s: the segment times are shifted by it.
        let entries = map_response(&response, &window(30 * 16_000, 480_000), "alice");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].start, 30.5);
        assert_eq!(entries[0].end, 31.5);
        assert_eq!(entries[0].text, "Hello");
        assert_eq!(entries[0].speaker, "alice");
        assert_eq!(entries[1].start, 32.0);
        assert_eq!(entries[1].end, 33.0);
        assert_eq!(entries[1].text, "world");

        let recorded = requests.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        let head = recorded[0].head.to_ascii_lowercase();
        assert!(
            head.contains("authorization: bearer test-secret-key-123"),
            "{head}"
        );
        assert!(head.contains("content-type: multipart/form-data"), "{head}");
        let body = String::from_utf8_lossy(&recorded[0].body);
        assert!(body.contains("voxtral-mini-transcribe-3"), "{body}");
        assert!(body.contains("timestamp_granularities"), "{body}");
        assert!(body.contains("segment"), "{body}");
        assert!(body.contains("language"), "{body}");
        assert!(body.contains("de"), "{body}");
        assert!(body.contains("chunk_0001.wav"), "{body}");
        assert!(body.contains("audio/wav"), "{body}");
        assert!(body.contains("wav-bytes"), "{body}");
        // Mistral's wire format has no OpenAI-style fields.
        assert!(!body.contains("verbose_json"), "{body}");
        assert!(!body.contains("timestamp_granularities[]"), "{body}");
    }

    /// The values of the multipart fields with this name, in order.
    fn form_values(body: &[u8], name: &str) -> Vec<String> {
        let body = String::from_utf8_lossy(body);
        let marker = format!("name=\"{name}\"\r\n\r\n");
        body.match_indices(&marker)
            .map(|(at, _)| {
                let rest = &body[at + marker.len()..];
                rest[..rest.find("\r\n").unwrap_or(rest.len())].to_string()
            })
            .collect()
    }

    #[test]
    fn test_openrouter_request_uses_the_openai_fields() {
        let (endpoint, requests) = spawn_mock(vec![Reply::Static(200, ok_body())]);
        let model = "fish-audio/transcribe-2-pro:free";
        let backend = test_backend_for(&OPENROUTER, model, &endpoint);
        backend
            .upload_chunk(TEST_KEY, b"wav-bytes", "chunk_0001.wav", Some("de"))
            .unwrap();
        let recorded = requests.lock().unwrap();
        let head = recorded[0].head.to_ascii_lowercase();
        assert!(
            head.contains("authorization: bearer test-secret-key-123"),
            "{head}"
        );
        let body = &recorded[0].body;
        assert_eq!(form_values(body, "model"), [model]);
        assert_eq!(form_values(body, "response_format"), ["verbose_json"]);
        assert_eq!(form_values(body, "timestamp_granularities[]"), ["segment"]);
        assert_eq!(form_values(body, "language"), ["de"]);
    }

    #[test]
    fn test_openrouter_400_drops_the_timestamp_fields_for_the_rest_of_the_run() {
        let (endpoint, requests) = spawn_mock(vec![
            Reply::Static(
                400,
                r#"{"error":{"message":"response_format verbose_json is not supported"}}"#
                    .to_string(),
            ),
            Reply::Static(200, r#"{"text":" plain text "}"#.to_string()),
            Reply::Static(200, r#"{"text":"second"}"#.to_string()),
        ]);
        let backend = test_backend_for(&OPENROUTER, "openai/gpt-4o-transcribe", &endpoint);
        let first = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap();
        // No segments: the text gets the chunk bounds.
        let entries = map_response(&first, &window(0, 480_000), "");
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].start, entries[0].end), (0.0, 30.0));
        assert_eq!(entries[0].text, "plain text");
        backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0002.wav", None)
            .unwrap();

        let recorded = requests.lock().unwrap();
        assert_eq!(recorded.len(), 3);
        assert_eq!(
            form_values(&recorded[0].body, "response_format"),
            ["verbose_json"]
        );
        for request in &recorded[1..] {
            assert!(form_values(&request.body, "response_format").is_empty());
            assert!(form_values(&request.body, "timestamp_granularities[]").is_empty());
        }
    }

    #[test]
    fn test_a_second_400_is_reported_and_not_retried() {
        let (endpoint, requests) = spawn_mock(vec![
            Reply::Static(400, "bad fields".to_string()),
            Reply::Static(400, "bad model".to_string()),
            Reply::Static(200, ok_body()),
        ]);
        let backend = test_backend_for(&OPENROUTER, "nope/model", &endpoint);
        let msg = format!(
            "{:#}",
            backend
                .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
                .unwrap_err()
        );
        assert!(
            msg.contains("OpenRouter API error: HTTP 400 bad model"),
            "{msg}"
        );
        assert_eq!(requests.lock().unwrap().len(), 2);
    }

    #[test]
    fn test_mistral_400_is_not_retried() {
        let (endpoint, requests) = spawn_mock(vec![
            Reply::Static(400, "bad request".to_string()),
            Reply::Static(200, ok_body()),
        ]);
        let backend = test_backend(&endpoint);
        let msg = format!(
            "{:#}",
            backend
                .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
                .unwrap_err()
        );
        assert!(msg.contains("Mistral API error: HTTP 400"), "{msg}");
        assert_eq!(requests.lock().unwrap().len(), 1);
    }

    #[test]
    fn test_upload_warning_names_the_upstream_provider_for_openrouter() {
        assert_eq!(
            upload_warning(&MISTRAL, "voxtral-mini-transcribe-3"),
            "Uploading audio to the Mistral cloud API (api.mistral.ai) for transcription. \
             Suppress this warning with --yes or POLYSCRIBE_CLOUD_OK=1."
        );
        assert_eq!(
            upload_warning(&OPENROUTER, "fish-audio/transcribe-2-pro:free"),
            "Uploading audio to the OpenRouter cloud API (openrouter.ai), which passes it on to \
             fish-audio, for transcription. Suppress this warning with --yes or \
             POLYSCRIBE_CLOUD_OK=1."
        );
        assert!(
            upload_warning(&OPENROUTER, "no-prefix")
                .contains("passes it on to the provider of the model,")
        );
    }

    #[test]
    fn test_key_check_accepts_rejects_and_reports() {
        let (endpoint, requests) =
            spawn_mock(vec![
            Reply::Static(200, r#"{"data":[]}"#.to_string()),
            Reply::Static(
                200,
                r#"{"data":{"free_model_daily_requests":{"used":1,"limit":1000,"remaining":999}}}"#
                    .to_string(),
            ),
            Reply::Static(200, "not json".to_string()),
            Reply::Static(401, r#"{"error":{"message":"User not found."}}"#.to_string()),
            Reply::EchoAuthHeader(500),
        ]);
        assert_eq!(
            check_key_at(&MISTRAL, TEST_KEY, &endpoint).unwrap(),
            KeyCheck::Accepted(None)
        );
        assert_eq!(
            check_key_at(&OPENROUTER, TEST_KEY, &endpoint).unwrap(),
            KeyCheck::Accepted(Some(
                "free models: 999 of 1000 requests left today".to_string()
            ))
        );
        assert_eq!(
            check_key_at(&OPENROUTER, TEST_KEY, &endpoint).unwrap(),
            KeyCheck::Accepted(None)
        );
        assert_eq!(
            check_key_at(&OPENROUTER, TEST_KEY, &endpoint).unwrap(),
            KeyCheck::Rejected(401)
        );
        let msg = format!(
            "{:#}",
            check_key_at(&MISTRAL, TEST_KEY, &endpoint).unwrap_err()
        );
        assert!(msg.contains("Mistral API error: HTTP 500"), "{msg}");
        assert!(!msg.contains(TEST_KEY), "{msg}");

        let recorded = requests.lock().unwrap();
        assert_eq!(recorded.len(), 5);
        let head = recorded[0].head.to_ascii_lowercase();
        assert!(head.starts_with("get "), "{head}");
        assert!(
            head.contains("authorization: bearer test-secret-key-123"),
            "{head}"
        );
        assert!(recorded[0].body.is_empty());
    }

    #[test]
    fn test_key_check_paths() {
        assert_eq!(
            format!("{}{}", MISTRAL.api_base, MISTRAL.key_check_path),
            "https://api.mistral.ai/v1/models"
        );
        assert_eq!(
            format!("{}{}", OPENROUTER.api_base, OPENROUTER.key_check_path),
            "https://openrouter.ai/api/v1/key"
        );
    }

    #[test]
    fn test_provider_by_id() {
        assert_eq!(provider_by_id("mistral").unwrap().name, "Mistral");
        assert_eq!(provider_by_id("openrouter").unwrap().name, "OpenRouter");
        assert!(provider_by_id("other").is_none());
        assert_eq!(
            OPENROUTER.endpoint(),
            "https://openrouter.ai/api/v1/audio/transcriptions"
        );
        assert_eq!(OPENROUTER.host(), "openrouter.ai");
    }

    #[test]
    fn test_429_is_retried_with_backoff_and_then_succeeds() {
        let (endpoint, requests) = spawn_mock(vec![
            Reply::Static(429, r#"{"message":"rate limited"}"#.to_string()),
            Reply::Static(200, ok_body()),
        ]);
        let backend = test_backend(&endpoint);
        let response = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap();
        assert_eq!(response.segments.len(), 2);
        assert_eq!(requests.lock().unwrap().len(), 2);
    }

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                reqwest::header::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                value.parse().unwrap(),
            );
        }
        map
    }

    fn epoch_ms(t: SystemTime) -> u64 {
        t.duration_since(UNIX_EPOCH).unwrap().as_millis() as u64
    }

    #[test]
    fn test_rate_limit_wait_reads_retry_after_seconds() {
        let map = headers(&[("Retry-After", " 7 ")]);
        assert_eq!(
            rate_limit_wait(&map, SystemTime::now()),
            Some(Duration::from_secs(7))
        );
    }

    #[test]
    fn test_rate_limit_wait_reads_a_future_reset_in_milliseconds() {
        let now = UNIX_EPOCH + Duration::from_secs(1_000_000);
        let reset = epoch_ms(now) + 12_345;
        let map = headers(&[("X-RateLimit-Reset", &reset.to_string())]);
        assert_eq!(
            rate_limit_wait(&map, now),
            Some(Duration::from_millis(12_345))
        );
    }

    #[test]
    fn test_rate_limit_wait_clamps_a_past_reset_to_zero() {
        let now = UNIX_EPOCH + Duration::from_secs(1_000_000);
        let reset = epoch_ms(now) - 5_000;
        let map = headers(&[("X-RateLimit-Reset", &reset.to_string())]);
        assert_eq!(rate_limit_wait(&map, now), Some(Duration::ZERO));
    }

    #[test]
    fn test_rate_limit_wait_ignores_garbage_and_http_dates() {
        let now = SystemTime::now();
        assert_eq!(rate_limit_wait(&HeaderMap::new(), now), None);
        let map = headers(&[
            ("Retry-After", "Wed, 21 Oct 2026 07:28:00 GMT"),
            ("X-RateLimit-Reset", "soon"),
        ]);
        assert_eq!(rate_limit_wait(&map, now), None);
    }

    #[test]
    fn test_rate_limit_wait_prefers_retry_after_over_the_reset() {
        let now = UNIX_EPOCH + Duration::from_secs(1_000_000);
        let reset = (epoch_ms(now) + 60_000).to_string();
        let map = headers(&[("Retry-After", "3"), ("X-RateLimit-Reset", &reset)]);
        assert_eq!(rate_limit_wait(&map, now), Some(Duration::from_secs(3)));
    }

    #[test]
    fn test_429_with_a_near_reset_waits_for_it_and_succeeds() {
        let reset = epoch_ms(SystemTime::now()) + 200;
        let (endpoint, requests) = spawn_mock(vec![
            Reply::WithHeaders(
                429,
                r#"{"message":"rate limited"}"#.to_string(),
                vec![format!("X-RateLimit-Reset: {reset}")],
            ),
            Reply::Static(200, ok_body()),
        ]);
        let backend = test_backend(&endpoint);
        let started = std::time::Instant::now();
        let response = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap();
        assert_eq!(response.segments.len(), 2);
        assert_eq!(requests.lock().unwrap().len(), 2);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn test_429_with_a_distant_reset_fails_at_once() {
        let reset = epoch_ms(SystemTime::now()) + 2 * 3600 * 1000;
        let (endpoint, requests) = spawn_mock(vec![
            Reply::WithHeaders(
                429,
                r#"{"message":"daily limit"}"#.to_string(),
                vec![format!("X-RateLimit-Reset: {reset}")],
            ),
            Reply::Static(200, ok_body()),
        ]);
        let backend = test_backend(&endpoint);
        let started = std::time::Instant::now();
        let err = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("HTTP 429"), "{msg}");
        assert!(msg.contains("resets in about"), "{msg}");
        assert!(!msg.contains(TEST_KEY), "{msg}");
        assert_eq!(requests.lock().unwrap().len(), 1);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn test_5xx_exhausts_the_bounded_retries() {
        let (endpoint, requests) = spawn_mock(vec![
            Reply::Static(500, "boom1".to_string()),
            Reply::Static(500, "boom2".to_string()),
            Reply::Static(503, "boom3".to_string()),
            Reply::Static(500, "boom4".to_string()),
        ]);
        let backend = test_backend(&endpoint);
        let err = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("HTTP 500"), "{msg}");
        assert!(msg.contains("no further retry"), "{msg}");
        // 1 initial attempt + MAX_RETRIES retries, and not one more.
        assert_eq!(requests.lock().unwrap().len(), 4);
    }

    #[test]
    fn test_401_is_not_retried_and_the_key_is_masked() {
        let (endpoint, requests) = spawn_mock(vec![
            Reply::EchoAuthHeader(401),
            Reply::Static(200, ok_body()),
        ]);
        let backend = test_backend(&endpoint);
        let err = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("HTTP 401"), "{msg}");
        assert!(
            !msg.contains(TEST_KEY),
            "the API key must never appear in an error message: {msg}"
        );
        assert!(msg.contains("***"), "the echoed key is scrubbed: {msg}");
        // A 4xx (other than 429) is never retried.
        assert_eq!(requests.lock().unwrap().len(), 1);
    }

    #[test]
    fn test_scrub_truncates_by_characters_not_bytes() {
        // 300 two-byte characters: 600 bytes, but under the 500 character cap.
        let short = "ä".repeat(300);
        assert_eq!(scrub(&short, TEST_KEY), short);
        let long = "ä".repeat(501);
        let out = scrub(&long, TEST_KEY);
        assert_eq!(out.chars().count(), 503);
        assert!(out.ends_with("ä..."), "{out}");
    }

    #[test]
    fn test_broken_json_response_is_an_error() {
        let (endpoint, _requests) =
            spawn_mock(vec![Reply::Static(200, "this is not json".to_string())]);
        let backend = test_backend(&endpoint);
        let err = backend
            .upload_chunk(TEST_KEY, b"x", "chunk_0001.wav", None)
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("not valid JSON"), "{msg}");
        assert!(!msg.contains(TEST_KEY), "{msg}");
    }

    #[test]
    fn test_response_without_segments_falls_back_to_chunk_bounds() {
        let response: TranscriptionResponse =
            serde_json::from_str(r#"{"text":" Hello world ","segments":[]}"#).unwrap();
        let w = window(60 * 16_000, 480_000); // 30 s window starting at 60 s
        let entries = map_response(&response, &w, "bob");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].start, 60.0);
        assert_eq!(entries[0].end, 90.0);
        assert_eq!(entries[0].text, "Hello world");
        assert_eq!(entries[0].speaker, "bob");
    }

    #[test]
    fn test_segments_without_times_are_dropped_and_text_fallback_used() {
        let response: TranscriptionResponse = serde_json::from_str(
            r#"{"text":"full text","segments":[{"text":"no times"},{"text":"  ","start":1.0,"end":2.0},{"text":"zero","start":2.0,"end":2.0}]}"#,
        )
        .unwrap();
        let entries = map_response(&response, &window(0, 16_000), "bob");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].text, "full text");
        assert_eq!(entries[0].start, 0.0);
        assert_eq!(entries[0].end, 1.0);
    }

    #[test]
    fn test_strip_control_tokens_removes_the_fish_speaker_token() {
        assert_eq!(
            strip_control_tokens(
                "<|speaker:0|> [voice from the audio] This is a short test recording."
            ),
            "[voice from the audio] This is a short test recording."
        );
    }

    #[test]
    fn test_strip_control_tokens_token_only_text_is_empty() {
        assert_eq!(strip_control_tokens(" <|speaker:0|><|endoftext|> "), "");
    }

    #[test]
    fn test_strip_control_tokens_leaves_text_without_tokens_untouched() {
        assert_eq!(
            strip_control_tokens("  a  b [music] <b> | > "),
            "a  b [music] <b> | >"
        );
    }

    #[test]
    fn test_strip_control_tokens_collapses_the_space_left_behind() {
        assert_eq!(strip_control_tokens("a <|x|>b"), "a b");
        assert_eq!(strip_control_tokens("a <|x|> b"), "a b");
        assert_eq!(
            strip_control_tokens("<|en|>Hello <|x|> world"),
            "Hello world"
        );
    }

    #[test]
    fn test_strip_control_tokens_keeps_unterminated_and_spaced_markers() {
        assert_eq!(strip_control_tokens("a <| b"), "a <| b");
        assert_eq!(strip_control_tokens("<| spaced |> hi"), "<| spaced |> hi");
        assert_eq!(strip_control_tokens("<|a <|b|> c"), "<|a c");
    }

    #[test]
    fn test_strip_control_tokens_does_not_join_neighbouring_words() {
        assert_eq!(
            strip_control_tokens("<|speaker:0|>Hello<|speaker:1|>World"),
            "Hello World"
        );
        assert_eq!(strip_control_tokens("ä<|x|>ö"), "ä ö");
        assert_eq!(strip_control_tokens("a<|x|>b"), "a b");
        assert_eq!(strip_control_tokens("Hello<|endoftext|>"), "Hello");
        assert_eq!(strip_control_tokens("<|x|>"), "");
    }

    #[test]
    fn test_strip_control_tokens_edge_cases() {
        assert_eq!(strip_control_tokens("<||>x"), "x");
        assert_eq!(strip_control_tokens("<|a|>b<|c|>"), "b");
        assert_eq!(strip_control_tokens("a |> b"), "a |> b");
        assert_eq!(strip_control_tokens("a |> <|x|> b"), "a |> b");
        assert_eq!(strip_control_tokens("<|<|x|>"), "<|");
        assert_eq!(strip_control_tokens("<|a|<|b|>"), "<|a|");
        // The `|` of an opener may also be the start of the closer.
        assert_eq!(strip_control_tokens("<|a<|>b"), "b");
    }

    #[test]
    fn test_strip_control_tokens_handles_multibyte_text() {
        assert_eq!(strip_control_tokens("日本<|x|>語"), "日本 語");
        assert_eq!(strip_control_tokens("<|spëaker:0|>ü"), "ü");
        assert_eq!(strip_control_tokens("é<|日本|>é"), "é é");
        assert_eq!(strip_control_tokens("<|\u{a0}x|> ö"), "<|\u{a0}x|> ö");
        assert_eq!(strip_control_tokens("ä <|ö ä"), "ä <|ö ä");
    }

    #[test]
    fn test_strip_control_tokens_runs_in_linear_time() {
        // Each of these was quadratic: every opener without a closer
        // searched the rest of the text again.
        let openers = "<|".repeat(200_000);
        assert_eq!(strip_control_tokens(&openers), openers);

        let spaced = format!("{}|>", "<|a ".repeat(100_000));
        assert_eq!(strip_control_tokens(&spaced), spaced.trim());
    }

    #[test]
    fn test_map_response_strips_control_tokens() {
        let response: TranscriptionResponse = serde_json::from_str(
            r#"{"text":"<|speaker:0|> full","segments":[{"text":"<|speaker:0|> [voice from the audio] Hello","start":0.0,"end":1.0},{"text":" <|endoftext|> ","start":1.0,"end":2.0},{"text":"world","start":2.0,"end":3.0}]}"#,
        )
        .unwrap();
        let entries = map_response(&response, &window(0, 48_000), "bob");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].text, "[voice from the audio] Hello");
        assert_eq!(entries[1].text, "world");

        let fallback: TranscriptionResponse =
            serde_json::from_str(r#"{"text":"<|speaker:0|> full text","segments":[]}"#).unwrap();
        let entries = map_response(&fallback, &window(0, 16_000), "bob");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].text, "full text");
    }

    #[test]
    fn test_map_response_uses_the_stripped_text_when_every_segment_is_a_token() {
        let response: TranscriptionResponse = serde_json::from_str(
            r#"{"text":"<|speaker:0|>Hello<|endoftext|>","segments":[{"text":"<|speaker:0|>","start":0.0,"end":1.0},{"text":" <|endoftext|> ","start":1.0,"end":2.0}]}"#,
        )
        .unwrap();
        let entries = map_response(&response, &window(0, 32_000), "bob");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].text, "Hello");
        assert_eq!(entries[0].start, 0.0);
        assert_eq!(entries[0].end, 2.0);
    }

    #[test]
    fn test_empty_response_produces_no_entries() {
        let response: TranscriptionResponse = serde_json::from_str("{}").unwrap();
        assert!(map_response(&response, &window(0, 16_000), "bob").is_empty());
    }

    #[test]
    fn test_cloud_consent_flag_and_env() {
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old = env::var(ENV_CLOUD_OK).ok();
        set_cloud_consent(true);
        assert!(cloud_consent_given());
        set_cloud_consent(false);
        unsafe { env::remove_var(ENV_CLOUD_OK) };
        assert!(!cloud_consent_given());
        unsafe { env::set_var(ENV_CLOUD_OK, "1") };
        assert!(cloud_consent_given());
        match old {
            Some(v) => unsafe { env::set_var(ENV_CLOUD_OK, v) },
            None => unsafe { env::remove_var(ENV_CLOUD_OK) },
        }
    }

    #[test]
    fn test_encode_wav_pcm16_header_and_samples() {
        let samples = [0.0f32, 0.5, -0.5, 1.0, -2.0]; // the last one clamps
        let wav = encode_wav_pcm16(&samples, WHISPER_SAMPLE_RATE);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1); // mono
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            16_000
        );
        assert_eq!(u16::from_le_bytes([wav[34], wav[35]]), 16); // bits
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]), 10);
        assert_eq!(wav.len(), 54);
        let s = |i: usize| i16::from_le_bytes([wav[44 + i * 2], wav[45 + i * 2]]);
        assert_eq!(s(0), 0);
        assert_eq!(s(1), 16384); // 0.5 * 32767 rounded
        assert_eq!(s(2), -16384);
        assert_eq!(s(3), 32767);
        assert_eq!(s(4), -32767); // clamped
    }

    /// A 40 s sine wave as a WAV file: longer than Mistral's 30 s window,
    /// shorter than OpenRouter's 300 s window.
    fn write_40s_wav(dir: &Path) -> std::path::PathBuf {
        let path = dir.join("long.wav");
        let samples: Vec<f32> = (0..40 * WHISPER_SAMPLE_RATE as usize)
            .map(|i| {
                (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / WHISPER_SAMPLE_RATE as f32).sin()
                    * 0.2
            })
            .collect();
        std::fs::write(&path, encode_wav_pcm16(&samples, WHISPER_SAMPLE_RATE)).unwrap();
        path
    }

    fn ffmpeg_available() -> bool {
        let found = std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_ok();
        if !found {
            eprintln!("SKIPPED: ffmpeg not available");
        }
        found
    }

    #[test]
    fn test_openrouter_sends_a_40_s_recording_as_one_request() {
        if !ffmpeg_available() {
            return;
        }
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old_key = env::var(OPENROUTER.env_api_key).ok();
        unsafe { env::set_var(OPENROUTER.env_api_key, TEST_KEY) };
        let tmp = tempfile::tempdir().unwrap();
        let path = write_40s_wav(tmp.path());

        let (endpoint, requests) = spawn_mock(vec![Reply::Static(200, ok_body())]);
        let mut backend = test_backend_for(&OPENROUTER, OPENROUTER.default_model, &endpoint);
        let entries = backend
            .transcribe(&path, "carol", Some("en"), None, None)
            .unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(requests.lock().unwrap().len(), 1);

        match old_key {
            Some(v) => unsafe { env::set_var(OPENROUTER.env_api_key, v) },
            None => unsafe { env::remove_var(OPENROUTER.env_api_key) },
        }
    }

    #[test]
    fn test_mistral_still_splits_a_40_s_recording_at_30_s() {
        if !ffmpeg_available() {
            return;
        }
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old_key = env::var(MISTRAL.env_api_key).ok();
        unsafe { env::set_var(MISTRAL.env_api_key, TEST_KEY) };
        let tmp = tempfile::tempdir().unwrap();
        let path = write_40s_wav(tmp.path());

        let (endpoint, requests) = spawn_mock(vec![
            Reply::Static(200, ok_body()),
            Reply::Static(200, ok_body()),
        ]);
        let mut backend = test_backend(&endpoint);
        backend
            .transcribe(&path, "carol", Some("en"), None, None)
            .unwrap();
        assert_eq!(requests.lock().unwrap().len(), 2);

        match old_key {
            Some(v) => unsafe { env::set_var(MISTRAL.env_api_key, v) },
            None => unsafe { env::remove_var(MISTRAL.env_api_key) },
        }
    }

    #[test]
    fn test_full_transcribe_over_mock_with_a_real_wav_file() {
        // The windowed decode needs ffmpeg; skip when it is not installed.
        if std::process::Command::new("ffmpeg")
            .arg("-version")
            .output()
            .is_err()
        {
            eprintln!("SKIPPED: ffmpeg not available");
            return;
        }
        let _guard = ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
        let old_key = env::var(MISTRAL.env_api_key).ok();
        unsafe { env::set_var(MISTRAL.env_api_key, TEST_KEY) };

        // A 2 s sine wave as a WAV file, written with the same encoder the
        // backend uses for its chunks.
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("input.wav");
        let samples: Vec<f32> = (0..2 * WHISPER_SAMPLE_RATE as usize)
            .map(|i| {
                (i as f32 * 440.0 * 2.0 * std::f32::consts::PI / WHISPER_SAMPLE_RATE as f32).sin()
                    * 0.2
            })
            .collect();
        std::fs::write(&path, encode_wav_pcm16(&samples, WHISPER_SAMPLE_RATE)).unwrap();

        let (endpoint, requests) = spawn_mock(vec![Reply::Static(200, ok_body())]);
        let mut backend = test_backend(&endpoint);
        let progress_values = std::sync::Mutex::new(Vec::new());
        let entries = backend
            .transcribe(
                &path,
                "carol",
                Some("en"),
                None,
                Some(&|p| {
                    progress_values.lock().unwrap().push(p);
                }),
            )
            .unwrap();
        // One window (2 s < 30 s), two segments at offset 0.
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].start, 0.5);
        assert_eq!(entries[0].end, 1.5);
        assert_eq!(entries[0].speaker, "carol");
        assert_eq!(entries[1].text, "world");
        assert_eq!(requests.lock().unwrap().len(), 1);
        let progress_values = progress_values.lock().unwrap();
        assert!(progress_values.contains(&100), "{progress_values:?}");

        match old_key {
            Some(v) => unsafe { env::set_var(MISTRAL.env_api_key, v) },
            None => unsafe { env::remove_var(MISTRAL.env_api_key) },
        }
    }
}
