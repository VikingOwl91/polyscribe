// SPDX-License-Identifier: MIT

//! The `key` subcommand: store, remove, and locate cloud API keys. The key
//! is read from a hidden prompt or stdin, never from argv, and never printed.

use std::io::{self, Read};

use anyhow::{Result, anyhow};
use clap::ValueEnum;
use polyscribe_core::cloud::{CloudProvider, KeySource};
use polyscribe_core::ui;

use crate::cli::{KeyCmd, KeyProvider};

pub fn run(cmd: KeyCmd) -> Result<()> {
    match cmd {
        KeyCmd::Set { provider } => set(provider.preset()),
        KeyCmd::Rm { provider } => remove(provider.preset()),
        KeyCmd::Status => status(),
    }
}

fn set(provider: &CloudProvider) -> Result<()> {
    let key = read_key(provider)?;
    provider.store_key_in_keyring(&key)?;
    ui::success(format!(
        "Stored the {} API key in the system keyring.",
        provider.name
    ));
    if std::env::var(provider.env_api_key).is_ok_and(|v| !v.trim().is_empty()) {
        ui::warn(format!(
            "{} is set and takes precedence over the keyring.",
            provider.env_api_key
        ));
    }
    if provider.token_file_configured()
        && let Some(path) = provider.token_file_path()
    {
        ui::note(
            "Token file",
            format!(
                "{} still holds a key. The keyring takes precedence; delete the file if you \
                 no longer need it. --engine auto still looks for this file.",
                ui::terminal_safe_path(&path)
            ),
        );
    }
    Ok(())
}

/// The key from a hidden prompt on a terminal, else the first line of
/// stdin. On a terminal with --no-interaction there is no hidden prompt, and
/// reading the terminal would echo the key, so that is an error.
fn read_key(provider: &CloudProvider) -> Result<String> {
    let raw = if polyscribe_core::stdin_is_tty() {
        if polyscribe_core::is_no_interaction() {
            return Err(anyhow!(
                "--no-interaction is set: pipe the {} API key on stdin instead",
                provider.name
            ));
        }
        ui::prompt_password(&format!("{} API key", provider.name))?
    } else {
        let mut input = String::new();
        io::stdin().read_to_string(&mut input)?;
        input.lines().next().unwrap_or_default().to_string()
    };
    let key = raw.trim();
    if key.is_empty() {
        return Err(anyhow!(
            "No {} API key given; nothing was stored.",
            provider.name
        ));
    }
    Ok(key.to_string())
}

fn remove(provider: &CloudProvider) -> Result<()> {
    if provider.remove_key_from_keyring()? {
        ui::success(format!(
            "Removed the {} API key from the system keyring.",
            provider.name
        ));
    } else {
        ui::info(format!(
            "No {} API key is stored in the system keyring.",
            provider.name
        ));
    }
    Ok(())
}

/// One line per provider on stdout: which source the key would come from.
fn status() -> Result<()> {
    for provider in KeyProvider::value_variants() {
        let preset = provider.preset();
        let source = match preset.key_source()? {
            Some(KeySource::Env(var)) => format!("environment variable {var}"),
            Some(KeySource::Keyring) => "system keyring".to_string(),
            Some(KeySource::TokenFile(path)) => {
                format!("token file {}", ui::terminal_safe_path(&path))
            }
            None => format!("no key (store one with `polyscribe key set {}`)", preset.id),
        };
        println!("{}: {source}", preset.id);
    }
    Ok(())
}
