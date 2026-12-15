// SPDX-License-Identifier: MIT

//! Wiring of the text cleanup rules (`polyscribe_core::cleanup`) into the
//! subcommands: the `Cleanup` of one run, and the places where it meets the
//! output of an engine.
//!
//! Every rule is keyed by the id of the model that produced the text. The
//! ids are: the model id sent to the API for the cloud engines, the model
//! file name for local Whisper (`ggml-base.bin`), and the model string of
//! the source for the local Voxtral wrapper.

use std::borrow::Cow;
use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;

use polyscribe_core::OutputEntry;
use polyscribe_core::backend::{BackendKind, TranscribeBackend};
use polyscribe_core::cleanup::{Cleanup, CleanupConfig};
use polyscribe_core::config::Config;
use polyscribe_core::youtube::CaptionCue;

use crate::cli::CleanupOpts;

/// The cleanup of one run: none with `--raw`, otherwise the `[cleanup]`
/// table of `config.toml` plus the presets of `--cleanup`.
///
/// A rule, glob or preset that does not compile fails the command here,
/// before any work starts.
pub fn build(config: &Config, opts: &CleanupOpts) -> Result<Cleanup> {
    if opts.raw {
        return Ok(Cleanup::none());
    }
    let default = CleanupConfig::default();
    let table = config.cleanup.as_ref().unwrap_or(&default);
    Ok(Cleanup::compile(table, &opts.cleanup)?)
}

/// The id of a local Whisper model: the file name of the model file.
pub fn whisper_model_id(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

/// Where the model id of a backend comes from.
#[derive(Debug, Clone)]
pub enum ModelId {
    /// Known when the backend is built: the model id sent to a cloud API.
    Named(String),
    /// The local Whisper model, found the way the backend finds it. It is
    /// resolved after a transcription succeeded, so the lookup cannot change
    /// the errors of a run without a model.
    LocalWhisper,
}

impl ModelId {
    fn resolve(&self) -> String {
        match self {
            Self::Named(id) => id.clone(),
            // The backend has found a model to produce the text, so this
            // finds it again. An empty id only matches rules without globs.
            Self::LocalWhisper => polyscribe_core::find_model_file()
                .map(|path| whisper_model_id(&path))
                .unwrap_or_default(),
        }
    }
}

/// A backend whose entries are cleaned with the rules of the model that
/// produced them.
struct CleaningBackend {
    inner: Box<dyn TranscribeBackend + Send + Sync>,
    cleanup: Cleanup,
    model: ModelId,
    /// The id of `model`, resolved on the first transcription.
    model_id: OnceLock<String>,
}

impl TranscribeBackend for CleaningBackend {
    fn kind(&self) -> BackendKind {
        self.inner.kind()
    }

    fn transcribe(
        &mut self,
        audio_path: &Path,
        speaker: &str,
        language: Option<&str>,
        gpu_layers: Option<u32>,
        progress: Option<&(dyn Fn(i32) + Send + Sync)>,
    ) -> polyscribe_core::prelude::Result<Vec<OutputEntry>> {
        let entries = self
            .inner
            .transcribe(audio_path, speaker, language, gpu_layers, progress)?;
        let model_id = self.model_id.get_or_init(|| self.model.resolve());
        Ok(self.cleanup.apply_entries(model_id, entries))
    }
}

/// Wrap `backend` so that its entries are cleaned for `model`. Without
/// rules the backend is returned as it is.
pub fn clean_backend(
    backend: Box<dyn TranscribeBackend + Send + Sync>,
    cleanup: &Cleanup,
    model: ModelId,
) -> Box<dyn TranscribeBackend + Send + Sync> {
    if cleanup.is_empty() {
        return backend;
    }
    Box::new(CleaningBackend {
        inner: backend,
        cleanup: cleanup.clone(),
        model,
        model_id: OnceLock::new(),
    })
}

/// The caption cues that remain after the cleanup of `model_id`: cleaned
/// text, and no cue whose text became empty. Without rules the cues are
/// borrowed unchanged. The cues of the transcript cache are never modified.
pub fn clean_cues<'a>(
    cleanup: &Cleanup,
    model_id: &str,
    cues: &'a [CaptionCue],
) -> Cow<'a, [CaptionCue]> {
    if cleanup.is_empty() {
        return Cow::Borrowed(cues);
    }
    Cow::Owned(
        cues.iter()
            .filter_map(|cue| {
                let text = cleanup.apply(model_id, &cue.text);
                (!text.is_empty()).then(|| CaptionCue {
                    text,
                    ..cue.clone()
                })
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use polyscribe_core::cleanup::CleanupRule;

    fn rule(models: &[&str], pattern: &str, replace: &str) -> CleanupRule {
        CleanupRule {
            models: models.iter().map(|m| (*m).to_string()).collect(),
            pattern: pattern.to_string(),
            replace: replace.to_string(),
        }
    }

    fn cleanup_with(rules: Vec<CleanupRule>) -> Cleanup {
        let config = CleanupConfig {
            presets: Vec::new(),
            rule: rules,
        };
        Cleanup::compile(&config, &[]).unwrap()
    }

    fn cue(text: &str) -> CaptionCue {
        CaptionCue {
            start_ms: 0,
            end_ms: 1000,
            text: text.to_string(),
            speaker: None,
            speaker_marker: false,
        }
    }

    struct FakeBackend {
        text: &'static str,
    }

    impl TranscribeBackend for FakeBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Cpu
        }
        fn transcribe(
            &mut self,
            _audio_path: &Path,
            speaker: &str,
            _language: Option<&str>,
            _gpu_layers: Option<u32>,
            _progress: Option<&(dyn Fn(i32) + Send + Sync)>,
        ) -> polyscribe_core::prelude::Result<Vec<OutputEntry>> {
            Ok(vec![
                OutputEntry {
                    id: 0,
                    speaker: speaker.to_string(),
                    start: 0.0,
                    end: 1.0,
                    text: self.text.to_string(),
                },
                OutputEntry {
                    id: 1,
                    speaker: speaker.to_string(),
                    start: 1.0,
                    end: 2.0,
                    text: "<|noise|>".to_string(),
                },
            ])
        }
    }

    fn run(cleanup: &Cleanup, model: &str) -> Vec<OutputEntry> {
        let mut backend = clean_backend(
            Box::new(FakeBackend {
                text: "hello <|noise|> world",
            }),
            cleanup,
            ModelId::Named(model.to_string()),
        );
        backend
            .transcribe(Path::new("a.wav"), "s", None, None, None)
            .unwrap()
    }

    #[test]
    fn the_whisper_model_id_is_the_file_name() {
        assert_eq!(
            whisper_model_id(Path::new("/models/ggml-base.bin")),
            "ggml-base.bin"
        );
        assert_eq!(
            whisper_model_id(Path::new("ggml-small.bin")),
            "ggml-small.bin"
        );
    }

    #[test]
    fn raw_ignores_the_config_and_the_presets() {
        let config = Config {
            cleanup: Some(CleanupConfig {
                presets: vec!["control-tokens".to_string()],
                rule: vec![rule(&[], "(unclosed", "")],
            }),
            ..Config::default()
        };
        let opts = CleanupOpts {
            cleanup: vec!["audio-events".to_string()],
            raw: true,
        };
        assert!(build(&config, &opts).unwrap().is_empty());
    }

    #[test]
    fn build_adds_the_cli_presets_to_the_config() {
        let config = Config::default();
        let opts = CleanupOpts {
            cleanup: vec!["control-tokens".to_string()],
            raw: false,
        };
        let cleanup = build(&config, &opts).unwrap();
        assert_eq!(
            cleanup.apply("any", "a <|speaker:0|> b"),
            "a b",
            "the preset applies to every model"
        );
        assert!(build(&config, &CleanupOpts::default()).unwrap().is_empty());
    }

    #[test]
    fn build_names_the_broken_rule() {
        let config = Config {
            cleanup: Some(CleanupConfig {
                presets: Vec::new(),
                rule: vec![rule(&[], "(unclosed", "")],
            }),
            ..Config::default()
        };
        let err = build(&config, &CleanupOpts::default()).unwrap_err();
        assert!(err.to_string().contains("cleanup.rule[0]"), "{err}");
    }

    #[test]
    fn a_backend_is_cleaned_with_the_rules_of_its_model() {
        let cleanup = cleanup_with(vec![rule(&["voxtral-*"], r"<\|noise\|>", "")]);
        let entries = run(&cleanup, "voxtral-mini-transcribe-3");
        assert_eq!(entries.len(), 1, "the entry that became empty is dropped");
        assert_eq!(entries[0].text, "hello world");

        let entries = run(&cleanup, "ggml-base.bin");
        assert_eq!(entries.len(), 2, "no rule of this model: untouched");
        assert_eq!(entries[0].text, "hello <|noise|> world");
    }

    #[test]
    fn a_backend_without_rules_is_not_wrapped() {
        let entries = run(&Cleanup::none(), "voxtral-mini-transcribe-3");
        assert_eq!(entries[0].text, "hello <|noise|> world");
        assert_eq!(entries[1].text, "<|noise|>");
    }

    #[test]
    fn cues_are_cleaned_and_empty_cues_dropped() {
        let cleanup = cleanup_with(vec![rule(&["ggml-*"], r"<\|noise\|>", "")]);
        let cues = vec![cue("a <|noise|> b"), cue("<|noise|>"), cue("c")];
        let cleaned = clean_cues(&cleanup, "ggml-base.bin", &cues);
        let texts: Vec<&str> = cleaned.iter().map(|cue| cue.text.as_str()).collect();
        assert_eq!(texts, ["a b", "c"]);
        assert_eq!(cues[0].text, "a <|noise|> b", "the input is not modified");

        let other = clean_cues(&cleanup, "voxtral-mini-transcribe-3", &cues);
        assert!(matches!(other, Cow::Owned(_)));
        assert_eq!(other[1].text, "<|noise|>");

        let raw = clean_cues(&Cleanup::none(), "ggml-base.bin", &cues);
        assert!(matches!(raw, Cow::Borrowed(_)));
    }
}
