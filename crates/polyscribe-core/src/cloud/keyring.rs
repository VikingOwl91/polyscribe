// SPDX-License-Identifier: MIT

//! API keys in the system keyring: the Secret Service (GNOME Keyring,
//! KWallet, KeePassXC) on Linux and the BSDs, the Keychain on macOS, and the
//! Credential Manager on Windows. Other platforms have no keyring support,
//! and the lookup goes on with the token file. Each key is one entry with the
//! service `polyscribe` and the provider id (`mistral`) as user name.
//!
//! The store is set up on the first keyring access, never at startup.
//! `POLYSCRIBE_NO_KEYRING=1` turns the keyring off: lookups skip it and
//! writes fail. Unit tests always get an in-memory mock store, so they can
//! never read or change the keyring of the machine they run on.
//!
//! Some `keyring_core::Error` variants carry the raw secret bytes, so those
//! errors are never formatted or passed on; [`describe`] maps every variant
//! to a message of its own.

use std::env;
use std::sync::{Arc, OnceLock};

use keyring_core::{CredentialStore, Entry};

/// Environment variable that turns the keyring off when set to `1`.
pub const ENV_NO_KEYRING: &str = "POLYSCRIBE_NO_KEYRING";

/// Service name of every PolyScribe keyring entry.
const SERVICE: &str = "polyscribe";

/// Why the keyring could not be used. The message never contains a key.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct KeyringError(String);

/// Read the key stored for `account`. No entry is `Ok(None)`, and so is an
/// entry that holds only whitespace.
pub(super) fn read(account: &str) -> Result<Option<String>, KeyringError> {
    match entry(account)?.get_password() {
        Ok(key) => {
            let key = key.trim();
            Ok((!key.is_empty()).then(|| key.to_string()))
        }
        Err(keyring_core::Error::NoEntry) => Ok(None),
        Err(e) => Err(describe(e)),
    }
}

/// Store `key` for `account`, replacing an existing entry.
pub(super) fn store(account: &str, key: &str) -> Result<(), KeyringError> {
    entry(account)?.set_password(key).map_err(describe)
}

/// Delete the entry of `account`. Returns whether there was one.
pub(super) fn delete(account: &str) -> Result<bool, KeyringError> {
    match entry(account)?.delete_credential() {
        Ok(()) => Ok(true),
        Err(keyring_core::Error::NoEntry) => Ok(false),
        Err(e) => Err(describe(e)),
    }
}

/// Whether a key could be stored: the opt-out is off and the platform store
/// can be set up. Reads and writes nothing.
pub(super) fn usable() -> Result<(), KeyringError> {
    entry("").map(drop)
}

fn entry(account: &str) -> Result<Entry, KeyringError> {
    if env::var(ENV_NO_KEYRING).is_ok_and(|v| v == "1") {
        return Err(KeyringError(format!(
            "the keyring is turned off ({ENV_NO_KEYRING}=1)"
        )));
    }
    ensure_store()?;
    Entry::new(SERVICE, account).map_err(describe)
}

/// Install the platform store as the default store, once per process. A
/// failure is remembered, so a missing session bus is not retried per key.
fn ensure_store() -> Result<(), KeyringError> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        platform_store()
            .map(keyring_core::set_default_store)
            .map_err(|e| describe(e).0)
    })
    .clone()
    .map_err(KeyringError)
}

#[cfg(test)]
fn platform_store() -> keyring_core::Result<Arc<CredentialStore>> {
    Ok(keyring_core::mock::Store::new()?)
}

#[cfg(all(
    not(test),
    unix,
    not(any(target_os = "macos", target_os = "ios", target_os = "android"))
))]
fn platform_store() -> keyring_core::Result<Arc<CredentialStore>> {
    Ok(zbus_secret_service_keyring_store::Store::new()?)
}

#[cfg(all(not(test), target_os = "macos"))]
fn platform_store() -> keyring_core::Result<Arc<CredentialStore>> {
    Ok(apple_native_keyring_store::keychain::Store::new()?)
}

#[cfg(all(not(test), target_os = "windows"))]
fn platform_store() -> keyring_core::Result<Arc<CredentialStore>> {
    Ok(windows_native_keyring_store::Store::new()?)
}

#[cfg(all(
    not(test),
    not(any(target_os = "macos", target_os = "windows")),
    not(all(
        unix,
        not(any(target_os = "macos", target_os = "ios", target_os = "android"))
    ))
))]
fn platform_store() -> keyring_core::Result<Arc<CredentialStore>> {
    Err(keyring_core::Error::NotSupportedByStore(
        "there is no system keyring support on this platform".to_string(),
    ))
}

/// A message for a keyring error that never includes secret bytes.
fn describe(error: keyring_core::Error) -> KeyringError {
    use keyring_core::Error as E;
    KeyringError(match error {
        E::NoEntry => "no key is stored".to_string(),
        E::NoStorageAccess(e) => format!("the keyring refused access (is it locked?): {e}"),
        E::PlatformFailure(e) => format!("the keyring service failed: {e}"),
        E::NoDefaultStore => "no keyring is available".to_string(),
        E::NotSupportedByStore(why) => why,
        E::Invalid(param, why) => format!("invalid keyring parameter {param}: {why}"),
        E::TooLong(attr, limit) => format!("keyring attribute {attr} exceeds {limit}"),
        E::BadEncoding(_) | E::BadDataFormat(..) => "the stored key is not valid text".to_string(),
        E::BadStoreFormat(why) => format!("the keyring has an unexpected format: {why}"),
        E::Ambiguous(entries) => format!(
            "{} keyring entries match; remove the duplicates in your keyring manager",
            entries.len()
        ),
        _ => "unexpected keyring error".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_describe_never_shows_secret_bytes() {
        let secret = b"leaked-secret-123".to_vec();
        for error in [
            keyring_core::Error::BadEncoding(secret.clone()),
            keyring_core::Error::BadDataFormat(secret.clone(), "x".into()),
        ] {
            let msg = describe(error).to_string();
            assert!(!msg.contains("leaked-secret-123"), "{msg}");
            assert_eq!(msg, "the stored key is not valid text");
        }
    }
}
