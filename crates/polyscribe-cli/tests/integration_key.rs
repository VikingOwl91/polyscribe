// SPDX-License-Identifier: MIT

//! Integration tests for the `key` subcommand. Every run sets
//! `POLYSCRIBE_NO_KEYRING=1`, so the system keyring of this machine is never
//! read or changed; the keyring round trip itself is covered by the unit
//! tests in `polyscribe-core` against a mock store.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_polyscribe")
}

fn key_command(config: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(bin());
    command
        .args(["--no-interaction", "key"])
        .args(args)
        .env("XDG_CONFIG_HOME", config)
        .env("HOME", config)
        .env("POLYSCRIBE_NO_KEYRING", "1")
        .env_remove("MISTRAL_API_KEY")
        .env_remove("POLYSCRIBE_MISTRAL_TOKEN_FILE")
        .env_remove("OPENROUTER_API_KEY")
        .env_remove("POLYSCRIBE_OPENROUTER_TOKEN_FILE");
    command
}

fn run_with_stdin(mut command: Command, input: &str) -> Output {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("launch polyscribe");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn status_names_the_winning_source_and_never_the_key() {
    let dir = tempfile::tempdir().unwrap();

    let none = key_command(dir.path(), &["status"]).output().unwrap();
    assert!(none.status.success());
    let stdout = String::from_utf8_lossy(&none.stdout);
    assert!(
        stdout.contains("mistral: no key (store one with `polyscribe key set mistral`)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("openrouter: no key (store one with `polyscribe key set openrouter`)"),
        "{stdout}"
    );

    let token = dir.path().join("mistral_token");
    std::fs::write(&token, "file-secret-key\n").unwrap();
    let file = key_command(dir.path(), &["status"])
        .env("POLYSCRIBE_MISTRAL_TOKEN_FILE", &token)
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&file.stdout);
    assert!(stdout.contains("mistral: token file "), "{stdout}");
    assert!(!stdout.contains("file-secret-key"), "{stdout}");

    let env = key_command(dir.path(), &["status"])
        .env("POLYSCRIBE_MISTRAL_TOKEN_FILE", &token)
        .env("MISTRAL_API_KEY", "env-secret-key")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&env.stdout);
    let stderr = String::from_utf8_lossy(&env.stderr);
    assert!(
        stdout.contains("mistral: environment variable MISTRAL_API_KEY"),
        "{stdout}"
    );
    assert!(!stdout.contains("env-secret-key") && !stderr.contains("env-secret-key"));
}

#[test]
fn set_reads_stdin_and_fails_cleanly_when_the_keyring_is_off() {
    let dir = tempfile::tempdir().unwrap();
    let mut command = key_command(dir.path(), &["set", "mistral"]);
    // A key check would fail on this proxy and warn; with the keyring off
    // the command must stop before it sends the key anywhere.
    command
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .env("https_proxy", "http://127.0.0.1:9");
    let output = run_with_stdin(command, "piped-secret-key\nsecond line\n");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("POLYSCRIBE_NO_KEYRING"), "{stderr}");
    assert!(!stderr.contains("Could not check"), "{stderr}");
    assert!(!stderr.contains("piped-secret-key"), "{stderr}");
}

#[test]
fn set_checks_the_keyring_before_it_reads_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut child = key_command(dir.path(), &["set", "openrouter"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("launch polyscribe");
    // Keep stdin open and silent: a command that reads the key first blocks
    // here, a command that checks the keyring first exits with the error.
    let stdin = child.stdin.take().unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let exited = loop {
        if child.try_wait().unwrap().is_some() {
            break true;
        }
        if Instant::now() >= deadline {
            break false;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    if !exited {
        child.kill().unwrap();
    }
    drop(stdin);
    let output = child.wait_with_output().unwrap();
    assert!(
        exited,
        "key set waited for the key before checking the keyring"
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("POLYSCRIBE_NO_KEYRING"), "{stderr}");
}

#[test]
fn set_names_the_alternatives_when_the_keyring_is_off() {
    let dir = tempfile::tempdir().unwrap();
    for (provider, env_var, token_file) in [
        ("mistral", "MISTRAL_API_KEY", "mistral_token"),
        ("openrouter", "OPENROUTER_API_KEY", "openrouter_token"),
    ] {
        let output = run_with_stdin(
            key_command(dir.path(), &["set", provider]),
            "the-secret-key\n",
        );
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(env_var), "{stderr}");
        assert!(stderr.contains(token_file), "{stderr}");
        assert!(stderr.contains("chmod 600"), "{stderr}");
        assert!(!stderr.contains("the-secret-key"), "{stderr}");
    }
}

#[test]
fn set_does_not_take_the_key_as_an_argument() {
    let dir = tempfile::tempdir().unwrap();
    let output = key_command(dir.path(), &["set", "mistral", "argv-secret-key"])
        .output()
        .unwrap();
    assert!(!output.status.success());
}

#[test]
fn rm_fails_cleanly_when_the_keyring_is_off() {
    let dir = tempfile::tempdir().unwrap();
    let output = key_command(dir.path(), &["rm", "mistral"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("POLYSCRIBE_NO_KEYRING"), "{stderr}");
}
