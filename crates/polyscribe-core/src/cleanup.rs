// SPDX-License-Identifier: MIT

//! Opt-in text cleanup of transcripts.
//!
//! Transcripts are raw by default: the model output is kept verbatim and
//! only trimmed. A [`Cleanup`] built from the `[cleanup]` table of
//! `config.toml` (and optional CLI additions) rewrites the text of every
//! entry with regex rules. A rule applies to the models whose id matches one
//! of its globs; shipped presets apply to every model and are off unless
//! named.

use std::borrow::Cow;

use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::OutputEntry;
use crate::prelude::{Error, Result};

/// Pattern of the `control-tokens` preset: a model control token such as
/// `<|speaker:0|>` or `<|endoftext|>`. The text between the delimiters may
/// be empty and holds no whitespace, `|` or `<`.
pub(crate) const CONTROL_TOKEN_PATTERN: &str = r"<\|[^\s|<]*\|>";

/// Pattern of the `audio-events` preset: a short bracketed annotation such as
/// `[music]` or `[speaking with a robotic voice]` on one line.
const AUDIO_EVENT_PATTERN: &str = r"\[[^\]\n]{1,80}\]";

/// The shipped presets: name and its (pattern, replacement) rules. They
/// apply to every model and only when named.
const PRESETS: &[(&str, &[(&str, &str)])] = &[
    ("control-tokens", &[(CONTROL_TOKEN_PATTERN, " ")]),
    ("audio-events", &[(AUDIO_EVENT_PATTERN, " ")]),
];

/// The `[cleanup]` table of `config.toml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupConfig {
    /// Names of the shipped presets to apply, in this order.
    #[serde(default)]
    pub presets: Vec<String>,
    /// User rules (`[[cleanup.rule]]`), applied after the presets, in order.
    #[serde(default)]
    pub rule: Vec<CleanupRule>,
}

/// One user rule of `[[cleanup.rule]]`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CleanupRule {
    /// Globs on the model id (`*` any run of characters including `/`, `?`
    /// one character, anchored, case-sensitive). Empty: every model.
    #[serde(default)]
    pub models: Vec<String>,
    /// Regular expression (`regex` crate syntax, linear time).
    pub pattern: String,
    /// Replacement text; `$1` and `${name}` refer to capture groups. Empty
    /// by default: the match is deleted.
    #[serde(default)]
    pub replace: String,
}

/// A compiled rule.
#[derive(Debug, Clone)]
struct Rule {
    /// Empty: applies to every model.
    models: Vec<Regex>,
    pattern: Regex,
    replace: String,
}

impl Rule {
    fn applies_to(&self, model_id: &str) -> bool {
        self.models.is_empty() || self.models.iter().any(|glob| glob.is_match(model_id))
    }
}

/// The compiled cleanup rules: presets in the order named, then user rules.
#[derive(Debug, Clone, Default)]
pub struct Cleanup {
    rules: Vec<Rule>,
}

/// Translate a model id glob into an anchored regex. Only `*` and `?` are
/// special.
fn glob_regex(glob: &str) -> std::result::Result<Regex, regex::Error> {
    let mut pattern = String::with_capacity(glob.len() + 8);
    pattern.push_str("(?s)^");
    let mut buf = [0u8; 4];
    for c in glob.chars() {
        match c {
            '*' => pattern.push_str(".*"),
            '?' => pattern.push('.'),
            other => pattern.push_str(&regex::escape(other.encode_utf8(&mut buf))),
        }
    }
    pattern.push('$');
    Regex::new(&pattern)
}

fn invalid(message: String) -> Error {
    Error::Other(message)
}

/// Collapse every run of whitespace to one space and trim.
fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

impl Cleanup {
    /// No rules: transcripts stay raw.
    pub fn none() -> Cleanup {
        Cleanup::default()
    }

    /// Compile `config` and the presets `extra_presets` (CLI additions,
    /// appended after the configured presets; duplicates are ignored).
    ///
    /// Fails on an unknown preset, an invalid regex or an invalid glob.
    pub fn compile(config: &CleanupConfig, extra_presets: &[String]) -> Result<Cleanup> {
        let mut rules = Vec::new();
        let mut seen: Vec<&str> = Vec::new();
        for name in config
            .presets
            .iter()
            .chain(extra_presets)
            .map(String::as_str)
        {
            if seen.contains(&name) {
                continue;
            }
            seen.push(name);
            let Some((_, preset_rules)) = PRESETS.iter().find(|(known, _)| *known == name) else {
                let known: Vec<&str> = PRESETS.iter().map(|(known, _)| *known).collect();
                return Err(invalid(format!(
                    "unknown cleanup preset \"{name}\" (known presets: {})",
                    known.join(", ")
                )));
            };
            for (pattern, replace) in *preset_rules {
                let pattern = Regex::new(pattern).map_err(|e| {
                    invalid(format!("cleanup preset \"{name}\": invalid pattern: {e}"))
                })?;
                rules.push(Rule {
                    models: Vec::new(),
                    pattern,
                    replace: (*replace).to_string(),
                });
            }
        }
        for (index, rule) in config.rule.iter().enumerate() {
            let models = rule
                .models
                .iter()
                .map(|glob| {
                    if glob.is_empty() {
                        return Err(invalid(format!(
                            "cleanup.rule[{index}]: invalid glob \"\" in models (empty)"
                        )));
                    }
                    glob_regex(glob).map_err(|e| {
                        invalid(format!(
                            "cleanup.rule[{index}]: invalid glob \"{glob}\" in models: {e}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let pattern = Regex::new(&rule.pattern).map_err(|e| {
                invalid(format!(
                    "cleanup.rule[{index}]: invalid pattern \"{}\": {e}",
                    rule.pattern
                ))
            })?;
            rules.push(Rule {
                models,
                pattern,
                replace: rule.replace.clone(),
            });
        }
        Ok(Cleanup { rules })
    }

    /// Whether there are no rules.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Clean `text` of the model `model_id`.
    ///
    /// Every rule that applies to the model runs in order with
    /// `replace_all`. When no rule changed the text, the result is the text
    /// trimmed and otherwise byte-identical; when a rule changed it, runs of
    /// whitespace collapse to one space and the result is trimmed.
    pub fn apply(&self, model_id: &str, text: &str) -> String {
        let mut current = Cow::Borrowed(text);
        let mut changed = false;
        for rule in self.rules.iter().filter(|rule| rule.applies_to(model_id)) {
            let replaced = rule.pattern.replace_all(&current, rule.replace.as_str());
            if let Cow::Owned(new) = replaced
                && new != *current
            {
                current = Cow::Owned(new);
                changed = true;
            }
        }
        if changed {
            collapse_whitespace(&current)
        } else {
            current.trim().to_string()
        }
    }

    /// Clean the text of every entry and drop the entries left empty. With
    /// no rules the entries come back unchanged.
    pub fn apply_entries(&self, model_id: &str, entries: Vec<OutputEntry>) -> Vec<OutputEntry> {
        if self.is_empty() {
            return entries;
        }
        entries
            .into_iter()
            .filter_map(|mut entry| {
                entry.text = self.apply(model_id, &entry.text);
                (!entry.text.is_empty()).then_some(entry)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preset(name: &str) -> Cleanup {
        let config = CleanupConfig {
            presets: vec![name.to_string()],
            ..Default::default()
        };
        Cleanup::compile(&config, &[]).unwrap()
    }

    fn user_rules(rules: &[(&[&str], &str, &str)]) -> Cleanup {
        let config = CleanupConfig {
            presets: Vec::new(),
            rule: rules
                .iter()
                .map(|&(models, pattern, replace)| CleanupRule {
                    models: models.iter().map(|m| m.to_string()).collect(),
                    pattern: pattern.to_string(),
                    replace: replace.to_string(),
                })
                .collect(),
        };
        Cleanup::compile(&config, &[]).unwrap()
    }

    fn tokens(text: &str) -> String {
        preset("control-tokens").apply("any/model", text)
    }

    fn entry(id: u64, text: &str) -> OutputEntry {
        OutputEntry {
            id,
            speaker: "bob".to_string(),
            start: id as f64,
            end: id as f64 + 1.0,
            text: text.to_string(),
        }
    }

    #[test]
    fn test_control_tokens_removes_the_fish_speaker_token() {
        assert_eq!(
            tokens("<|speaker:0|> [voice from the audio] This is a short test recording."),
            "[voice from the audio] This is a short test recording."
        );
    }

    #[test]
    fn test_control_tokens_token_only_text_is_empty() {
        assert_eq!(tokens(" <|speaker:0|><|endoftext|> "), "");
    }

    #[test]
    fn test_control_tokens_leaves_text_without_tokens_only_trimmed() {
        assert_eq!(tokens("  a  b [music] <b> | > "), "a  b [music] <b> | >");
    }

    #[test]
    fn test_control_tokens_collapses_the_space_left_behind() {
        assert_eq!(tokens("a <|x|>b"), "a b");
        assert_eq!(tokens("a <|x|> b"), "a b");
        assert_eq!(tokens("<|en|>Hello <|x|> world"), "Hello world");
    }

    #[test]
    fn test_control_tokens_keeps_unterminated_and_spaced_markers() {
        assert_eq!(tokens("a <| b"), "a <| b");
        assert_eq!(tokens("<| spaced |> hi"), "<| spaced |> hi");
        assert_eq!(tokens("<|a <|b|> c"), "<|a c");
    }

    #[test]
    fn test_control_tokens_does_not_join_neighbouring_words() {
        assert_eq!(
            tokens("<|speaker:0|>Hello<|speaker:1|>World"),
            "Hello World"
        );
        assert_eq!(tokens("ä<|x|>ö"), "ä ö");
        assert_eq!(tokens("a<|x|>b"), "a b");
        assert_eq!(tokens("Hello<|endoftext|>"), "Hello");
        assert_eq!(tokens("<|x|>"), "");
    }

    #[test]
    fn test_control_tokens_edge_cases() {
        assert_eq!(tokens("<||>x"), "x");
        assert_eq!(tokens("<|a|>b<|c|>"), "b");
        assert_eq!(tokens("a |> b"), "a |> b");
        assert_eq!(tokens("a |> <|x|> b"), "a |> b");
        assert_eq!(tokens("<|<|x|>"), "<|");
        assert_eq!(tokens("<|a|<|b|>"), "<|a|");
        // The inner text holds no "<" or "|": this is not a token.
        assert_eq!(tokens("<|a<|>b"), "<|a<|>b");
    }

    #[test]
    fn test_control_tokens_handles_multibyte_text() {
        assert_eq!(tokens("日本<|x|>語"), "日本 語");
        assert_eq!(tokens("<|spëaker:0|>ü"), "ü");
        assert_eq!(tokens("é<|日本|>é"), "é é");
        assert_eq!(tokens("<|\u{a0}x|> ö"), "<|\u{a0}x|> ö");
        assert_eq!(tokens("ä <|ö ä"), "ä <|ö ä");
    }

    #[test]
    fn test_control_tokens_runs_in_linear_time() {
        let openers = "<|".repeat(200_000);
        assert_eq!(tokens(&openers), openers);

        let spaced = format!("{}|>", "<|a ".repeat(100_000));
        assert_eq!(tokens(&spaced), spaced.trim());
    }

    #[test]
    fn test_audio_events_removes_bracketed_annotations() {
        let cleanup = preset("audio-events");
        assert_eq!(
            cleanup.apply("m", "[music] Hello [voice from the audio] world"),
            "Hello world"
        );
        assert_eq!(
            cleanup.apply("m", "[speaking with a robotic voice]Hi"),
            "Hi"
        );
        assert_eq!(cleanup.apply("m", "a [laughs]. b"), "a . b");
    }

    #[test]
    fn test_audio_events_keeps_what_is_not_a_short_annotation() {
        let cleanup = preset("audio-events");
        let long = format!("[{}] x", "a".repeat(81));
        assert_eq!(cleanup.apply("m", &long), long);
        assert_eq!(cleanup.apply("m", "[a\nb] x"), "[a\nb] x");
        assert_eq!(cleanup.apply("m", "[] x"), "[] x");
        assert_eq!(cleanup.apply("m", "x [unterminated"), "x [unterminated");
        assert_eq!(cleanup.apply("m", "<|speaker:0|> hi"), "<|speaker:0|> hi");
    }

    #[test]
    fn test_presets_apply_in_the_order_named_and_to_every_model() {
        let config = CleanupConfig {
            presets: vec!["audio-events".to_string(), "control-tokens".to_string()],
            ..Default::default()
        };
        let cleanup = Cleanup::compile(&config, &[]).unwrap();
        for model in ["fish-audio/s2-pro", "voxtral-mini-latest", ""] {
            assert_eq!(cleanup.apply(model, "<|speaker:0|> [music] Hi"), "Hi");
        }
    }

    #[test]
    fn test_extra_presets_are_appended_without_duplicates() {
        let config = CleanupConfig {
            presets: vec!["control-tokens".to_string()],
            ..Default::default()
        };
        let extra = vec!["control-tokens".to_string(), "audio-events".to_string()];
        let cleanup = Cleanup::compile(&config, &extra).unwrap();
        assert_eq!(cleanup.rules.len(), 2);
        assert_eq!(cleanup.apply("m", "<|x|> [y] z"), "z");

        let twice = CleanupConfig {
            presets: vec!["audio-events".to_string(), "audio-events".to_string()],
            ..Default::default()
        };
        assert_eq!(Cleanup::compile(&twice, &[]).unwrap().rules.len(), 1);
    }

    #[test]
    fn test_glob_matches_a_prefix_with_a_wildcard() {
        let cleanup = user_rules(&[(&["fish-audio/*"], "x", "y")]);
        assert_eq!(cleanup.apply("fish-audio/s2-pro", "x"), "y");
        assert_eq!(cleanup.apply("fish-audio/", "x"), "y");
        assert_eq!(cleanup.apply("other/fish-audio/s2-pro", "x"), "x");
        assert_eq!(cleanup.apply("fish-audio", "x"), "x");
    }

    #[test]
    fn test_glob_question_mark_matches_exactly_one_character() {
        let cleanup = user_rules(&[(&["openai/whisper-?"], "x", "y")]);
        assert_eq!(cleanup.apply("openai/whisper-1", "x"), "y");
        assert_eq!(cleanup.apply("openai/whisper-", "x"), "x");
        assert_eq!(cleanup.apply("openai/whisper-12", "x"), "x");
    }

    #[test]
    fn test_glob_exact_id_is_anchored_and_case_sensitive() {
        let cleanup = user_rules(&[(&["voxtral-mini-latest"], "x", "y")]);
        assert_eq!(cleanup.apply("voxtral-mini-latest", "x"), "y");
        assert_eq!(cleanup.apply("voxtral-mini-latest-2", "x"), "x");
        assert_eq!(cleanup.apply("my-voxtral-mini-latest", "x"), "x");
        assert_eq!(cleanup.apply("Voxtral-Mini-Latest", "x"), "x");
    }

    #[test]
    fn test_glob_star_matches_slashes_and_other_characters_are_literal() {
        let cleanup = user_rules(&[(&["a/*/c"], "x", "y")]);
        assert_eq!(cleanup.apply("a/b/c", "x"), "y");
        assert_eq!(cleanup.apply("a/b/b/c", "x"), "y");
        assert_eq!(cleanup.apply("a/c", "x"), "x");

        let literal = user_rules(&[(&["a.b+(c)[d]"], "x", "y")]);
        assert_eq!(literal.apply("a.b+(c)[d]", "x"), "y");
        assert_eq!(literal.apply("axb+(c)[d]", "x"), "x");
    }

    #[test]
    fn test_any_of_several_globs_applies_and_no_globs_means_every_model() {
        let several = user_rules(&[(&["a/*", "b/*"], "x", "y")]);
        assert_eq!(several.apply("a/1", "x"), "y");
        assert_eq!(several.apply("b/1", "x"), "y");
        assert_eq!(several.apply("c/1", "x"), "x");

        let every = user_rules(&[(&[], "x", "y")]);
        assert_eq!(every.apply("anything", "x"), "y");
    }

    #[test]
    fn test_rules_run_in_order() {
        let forward = user_rules(&[(&[], "a", "b"), (&[], "b", "c")]);
        assert_eq!(forward.apply("m", "a"), "c");
        let backward = user_rules(&[(&[], "b", "c"), (&[], "a", "b")]);
        assert_eq!(backward.apply("m", "a"), "b");
    }

    #[test]
    fn test_presets_run_before_user_rules() {
        let config = CleanupConfig {
            presets: vec!["control-tokens".to_string()],
            rule: vec![CleanupRule {
                models: Vec::new(),
                pattern: "Hello".to_string(),
                replace: "Hi".to_string(),
            }],
        };
        let cleanup = Cleanup::compile(&config, &[]).unwrap();
        assert_eq!(cleanup.apply("m", "<|x|>Hello"), "Hi");
    }

    #[test]
    fn test_replacement_may_refer_to_capture_groups() {
        let cleanup = user_rules(&[(&[], r"(\w+)@(\w+)", "$2 at $1")]);
        assert_eq!(cleanup.apply("m", "bob@example"), "example at bob");
    }

    #[test]
    fn test_replace_defaults_to_deleting_the_match() {
        let config: CleanupConfig = toml::from_str("[[rule]]\npattern = \"um,? \"\n").unwrap();
        let cleanup = Cleanup::compile(&config, &[]).unwrap();
        assert_eq!(cleanup.apply("m", "so um, yes"), "so yes");
    }

    #[test]
    fn test_unchanged_text_is_only_trimmed() {
        let cleanup = user_rules(&[(&[], "zzz", "")]);
        assert_eq!(cleanup.apply("m", "  a  b\n c  "), "a  b\n c");
    }

    #[test]
    fn test_changed_text_collapses_whitespace() {
        let cleanup = user_rules(&[(&[], "zzz", "")]);
        assert_eq!(cleanup.apply("m", " a  zzz\n b "), "a b");
    }

    #[test]
    fn test_a_rule_that_does_not_change_the_text_does_not_collapse_it() {
        let cleanup = user_rules(&[(&[], "a", "a")]);
        assert_eq!(cleanup.apply("m", "a  b"), "a  b");
    }

    #[test]
    fn test_unknown_preset_is_an_error_listing_the_known_ones() {
        let config = CleanupConfig {
            presets: vec!["control-token".to_string()],
            ..Default::default()
        };
        let message = Cleanup::compile(&config, &[]).unwrap_err().to_string();
        assert!(message.contains("control-token"), "{message}");
        assert!(message.contains("control-tokens"), "{message}");
        assert!(message.contains("audio-events"), "{message}");

        let message = Cleanup::compile(&CleanupConfig::default(), &["nope".to_string()])
            .unwrap_err()
            .to_string();
        assert!(message.contains("nope"), "{message}");
    }

    #[test]
    fn test_invalid_regex_is_an_error_naming_the_rule_and_pattern() {
        let config = CleanupConfig {
            presets: Vec::new(),
            rule: vec![
                CleanupRule {
                    models: Vec::new(),
                    pattern: "fine".to_string(),
                    replace: String::new(),
                },
                CleanupRule {
                    models: Vec::new(),
                    pattern: "(unclosed".to_string(),
                    replace: String::new(),
                },
            ],
        };
        let message = Cleanup::compile(&config, &[]).unwrap_err().to_string();
        assert!(message.contains("cleanup.rule[1]"), "{message}");
        assert!(message.contains("(unclosed"), "{message}");
    }

    #[test]
    fn test_empty_glob_is_an_error_naming_the_rule() {
        let config = CleanupConfig {
            presets: Vec::new(),
            rule: vec![CleanupRule {
                models: vec![String::new()],
                pattern: "x".to_string(),
                replace: String::new(),
            }],
        };
        let message = Cleanup::compile(&config, &[]).unwrap_err().to_string();
        assert!(message.contains("cleanup.rule[0]"), "{message}");
        assert!(message.contains("glob"), "{message}");
    }

    #[test]
    fn test_none_is_raw_and_leaves_entries_unchanged() {
        let cleanup = Cleanup::none();
        assert!(cleanup.is_empty());
        let entries = vec![entry(0, "  <|x|> [y]  "), entry(1, "")];
        assert_eq!(cleanup.apply_entries("m", entries.clone()), entries);
        assert!(
            Cleanup::compile(&CleanupConfig::default(), &[])
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn test_apply_entries_cleans_the_text_and_drops_empty_entries() {
        let cleanup = preset("control-tokens");
        let entries = vec![
            entry(0, "<|speaker:0|> Hello"),
            entry(1, " <|endoftext|> "),
            entry(2, "world"),
        ];
        let got = cleanup.apply_entries("m", entries);
        assert_eq!(got, vec![entry(0, "Hello"), entry(2, "world")]);
    }

    #[test]
    fn test_apply_entries_only_applies_rules_of_the_model() {
        let cleanup = user_rules(&[(&["fish-audio/*"], "x", "")]);
        let entries = vec![entry(0, "a x b")];
        assert_eq!(
            cleanup.apply_entries("fish-audio/s2", entries.clone())[0].text,
            "a b"
        );
        assert_eq!(cleanup.apply_entries("other", entries)[0].text, "a x b");
    }
}
