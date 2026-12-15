// SPDX-License-Identifier: MIT

//! The `key` subcommand: store, remove, and locate cloud API keys. The key
//! is read from a hidden prompt or stdin, never from argv, and never printed.

use std::io::{self, Read};

use anyhow::{Result, anyhow};
use clap::ValueEnum;
use polyscribe_core::cloud::{CloudProvider, KeyCheck, KeySource};
use polyscribe_core::ui;

use crate::cli::{KeyCmd, Provider};

pub fn run(cmd: KeyCmd) -> Result<()> {
    match cmd {
        KeyCmd::Set {
            provider,
            no_verify,
        } => set(provider.preset(), !no_verify),
        KeyCmd::Rm { provider } => remove(provider.preset()),
        KeyCmd::Status => status(),
    }
}

fn set(provider: &CloudProvider, verify: bool) -> Result<()> {
    // A keyring that cannot take the key fails here, before the key is asked
    // for and long before it goes over the network.
    provider.check_keyring_usable()?;
    let key = read_key(provider)?;
    if verify && let Some(note) = verify_key(provider, &key)? {
        ui::info(note);
    }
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

/// Ask the provider whether it accepts the key. A refused key is an error
/// and is not stored; when the provider cannot be asked, the key is stored
/// anyway with a warning. Returns a note on the key's limits, if any.
fn verify_key(provider: &CloudProvider, key: &str) -> Result<Option<String>> {
    match polyscribe_core::cloud::check_key(provider, key) {
        Ok(KeyCheck::Accepted(limits)) => Ok(Some(match limits {
            Some(limits) => format!("{} accepted the key ({limits}).", provider.name),
            None => format!("{} accepted the key.", provider.name),
        })),
        Ok(KeyCheck::Rejected(status)) => Err(anyhow!(
            "{} rejected the key (HTTP {status}); nothing was stored. Check it at {}.",
            provider.name,
            provider.key_url
        )),
        Err(error) => {
            ui::warn(format!(
                "Could not check the key with {} ({error:#}); storing it unchecked.",
                provider.name
            ));
            Ok(None)
        }
    }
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
    non_empty_key(provider, &raw)
}

fn non_empty_key(provider: &CloudProvider, raw: &str) -> Result<String> {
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
    for provider in Provider::value_variants() {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_key_is_refused_and_a_key_is_trimmed() {
        let provider = Provider::Mistral.preset();
        let error = non_empty_key(provider, "  \n").unwrap_err();
        assert!(error.to_string().contains("No Mistral API key given"));
        assert_eq!(non_empty_key(provider, " abc \n").unwrap(), "abc");
    }
}
