// SPDX-License-Identifier: MIT

//! Integration tests for the text cleanup wiring of the CLI.
//!
//! The binary runs against a temporary `config.toml` (`POLYSCRIBE_CONFIG`).
//! Nothing here touches the network, a keyring or a real model.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const INVALID_RULE_CONFIG: &str = "[[cleanup.rule]]\npattern = \"(unclosed\"\n";

/// The binary with a private home next to `config`, so that no cache, model
/// or credential of the machine is read.
fn polyscribe_cmd(config: &Path) -> Command {
    let home = config.parent().unwrap().join("home");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_polyscribe"));
    cmd.env("POLYSCRIBE_CONFIG", config)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env_remove("POLYSCRIBE_MODELS_DIR")
        .env_remove("WHISPER_MODEL")
        .env("POLYSCRIBE_NO_KEYRING", "1")
        .env_remove("MISTRAL_API_KEY")
        .env_remove("POLYSCRIBE_MISTRAL_TOKEN_FILE")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("POLYSCRIBE_OPENROUTER_TOKEN_FILE");
    cmd
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn write_config(dir: &Path, body: &str) -> PathBuf {
    let path = dir.join("config.toml");
    std::fs::write(&path, body).unwrap();
    path
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn an_invalid_rule_in_config_toml_fails_transcribe_before_any_work() {
    let dir = tempfile::tempdir().unwrap();
    let config = write_config(dir.path(), INVALID_RULE_CONFIG);
    let output = polyscribe_cmd(&config)
        .arg("transcribe")
        .arg(fixture("1-s0wlz.json"))
        .output()
        .unwrap();
    assert!(!output.status.success(), "{}", stderr(&output));
    let err = stderr(&output);
    assert!(err.contains("cleanup.rule[0]"), "{err}");
    assert!(
        stdout(&output).is_empty(),
        "nothing may be written: {}",
        stdout(&output)
    );
}

#[test]
fn an_unknown_cleanup_preset_on_the_command_line_fails_transcribe() {
    let dir = tempfile::tempdir().unwrap();
    let config = write_config(dir.path(), "");
    let output = polyscribe_cmd(&config)
        .args(["transcribe", "--cleanup", "no-such-preset"])
        .arg(fixture("1-s0wlz.json"))
        .output()
        .unwrap();
    assert!(!output.status.success(), "{}", stderr(&output));
    let err = stderr(&output);
    assert!(err.contains("unknown cleanup preset"), "{err}");
    assert!(err.contains("no-such-preset"), "{err}");
}

#[test]
fn raw_ignores_the_cleanup_table_of_config_toml() {
    let dir = tempfile::tempdir().unwrap();
    let config = write_config(dir.path(), INVALID_RULE_CONFIG);
    let output = polyscribe_cmd(&config)
        .args(["transcribe", "--raw"])
        .arg(fixture("1-s0wlz.json"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    assert!(stdout(&output).contains("S0wlz speaks second"));
}

#[test]
fn json_transcripts_are_merged_without_cleanup() {
    let dir = tempfile::tempdir().unwrap();
    let config = write_config(
        dir.path(),
        "[cleanup]\npresets = [\"audio-events\"]\n\n[[cleanup.rule]]\npattern = \"S0wlz\"\nreplace = \"X\"\n",
    );
    let output = polyscribe_cmd(&config)
        .args(["transcribe", "--cleanup", "control-tokens"])
        .arg(fixture("1-s0wlz.json"))
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", stderr(&output));
    let text = stdout(&output);
    assert!(text.contains("S0wlz speaks second"), "{text}");
    assert!(!text.contains("X speaks second"), "{text}");
}

#[test]
fn an_invalid_rule_fails_record_before_the_capture_starts() {
    let dir = tempfile::tempdir().unwrap();
    let config = write_config(dir.path(), INVALID_RULE_CONFIG);
    // A capture program that cannot start: the test must never open a
    // microphone, even when the cleanup check does not stop the run.
    let output = polyscribe_cmd(&config)
        .env(
            "POLYSCRIBE_CAPTURE_PROGRAM",
            "/nonexistent/polyscribe-capture",
        )
        .arg("record")
        .output()
        .unwrap();
    assert!(!output.status.success(), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("cleanup.rule[0]"),
        "{}",
        stderr(&output)
    );
}

#[test]
fn an_invalid_rule_fails_youtube_before_the_download() {
    let dir = tempfile::tempdir().unwrap();
    let config = write_config(dir.path(), INVALID_RULE_CONFIG);
    // A downloader that cannot start: the test must never reach the
    // network, even when the cleanup check does not stop the run.
    let output = polyscribe_cmd(&config)
        .env("POLYSCRIBE_YTDLP", "/nonexistent/yt-dlp")
        .args(["youtube", "https://youtu.be/dQw4w9WgXcQ"])
        .output()
        .unwrap();
    assert!(!output.status.success(), "{}", stderr(&output));
    assert!(
        stderr(&output).contains("cleanup.rule[0]"),
        "{}",
        stderr(&output)
    );
}
