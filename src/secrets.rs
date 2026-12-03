use keyring::{Entry, Error};

const KEYRING_SERVICE: &str = "io.github.marioalabi.Utakiri";

/// Supported external API credentials managed securely via OS Keyring or environment variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecretKind {
    GeminiApiKey,
    BraveApiKey,
    SerperApiKey,
}

impl SecretKind {
    pub const ALL: [Self; 3] = [Self::GeminiApiKey, Self::BraveApiKey, Self::SerperApiKey];

    pub fn account(self) -> &'static str {
        match self {
            Self::GeminiApiKey => "gemini_api_key",
            Self::BraveApiKey => "brave_api_key",
            Self::SerperApiKey => "serper_api_key",
        }
    }

    pub fn env_var(self) -> &'static str {
        match self {
            Self::GeminiApiKey => "GEMINI_API_KEY",
            Self::BraveApiKey => "BRAVE_API_KEY",
            Self::SerperApiKey => "SERPER_API_KEY",
        }
    }
}

/// Check whether the OS keyring backend (Secret Service / Windows Credential Manager / Keychain) is available.
pub fn keyring_available() -> Result<(), String> {
    Entry::store_status()
        .as_ref()
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// Return true when the active environment sets a non-empty override variable for `kind`.
pub fn is_env_override(kind: SecretKind) -> bool {
    std::env::var(kind.env_var())
        .ok()
        .is_some_and(|v| !v.trim().is_empty())
}

/// Resolve credential: environment variable takes precedence, falling back to OS keyring.
pub fn get_secret(kind: SecretKind) -> Option<String> {
    if let Ok(env_val) = std::env::var(kind.env_var()) {
        let trimmed = env_val.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    get_stored_secret(kind).ok().flatten()
}

/// Read only the credential stored in the OS keyring (`Ok(None)` when absent).
pub fn get_stored_secret(kind: SecretKind) -> Result<Option<String>, String> {
    let entry = Entry::new(KEYRING_SERVICE, kind.account()).map_err(|e| e.to_string())?;
    match entry.get_password() {
        Ok(val) => {
            let trimmed = val.trim().to_string();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed))
            }
        }
        Err(Error::NoEntry) => Ok(None),
        Err(e) => Err(e.to_string()),
    }
}

/// Save or delete a credential inside the OS keyring (never written to `settings.json`).
pub fn set_secret(kind: SecretKind, value: &str) -> Result<(), String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return delete_secret(kind);
    }
    let entry = Entry::new(KEYRING_SERVICE, kind.account()).map_err(|e| e.to_string())?;
    entry.set_password(trimmed).map_err(|e| e.to_string())
}

/// Delete a stored credential from the OS keyring if present.
pub fn delete_secret(kind: SecretKind) -> Result<(), String> {
    let entry = Entry::new(KEYRING_SERVICE, kind.account()).map_err(|e| e.to_string())?;
    match entry.delete_credential() {
        Ok(()) | Err(Error::NoEntry) => Ok(()),
        Err(e) => Err(e.to_string()),
    }
}
