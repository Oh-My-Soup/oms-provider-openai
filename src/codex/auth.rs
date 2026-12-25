//! Optional `oms-auth` integration helpers (`feature = "oms-auth"`) bridging
//! [`oms_auth::BrokeredCredentialHandle`] and [`oms_auth::BrokerRegistrationSpec`] into
//! [`CodexResponsesConfig`] without ever exposing raw `OAuth` tokens (`R19`, `CS-54`, `CS-56`).

use oms_auth::{
    BrokerRegistrationSpec, BrokeredCredentialHandle, ProviderId, StoredCredentialMeta,
};
use oms_contracts::{ProviderAccountAffinity, RedirectPolicy, SecretHandleId};

use super::config::{ChatGptAccountId, CodexResponsesConfig};
use crate::{
    config::PROVIDER_MODULE_ID,
    endpoint::{
        contains_encoded_path_traversal, resolve_codex_compact_endpoint,
        resolve_codex_reset_credits_consume_endpoint, resolve_codex_reset_credits_endpoint,
        resolve_codex_responses_endpoint, resolve_codex_usage_endpoint,
    },
    error::OpenAiError,
};

/// Construct a fail-closed [`BrokerRegistrationSpec`] scoping an `openai-codex` `OAuth` credential
/// strictly to the resolved Codex Responses and remote-compaction endpoints (`POST` only,
/// `RedirectPolicy::DenyAll`, `Authorization: Bearer ` injection).
pub fn codex_broker_registration_spec(
    base_or_endpoint_url: &str,
) -> Result<BrokerRegistrationSpec, OpenAiError> {
    let expected_origin = validate_codex_registration_base_url(base_or_endpoint_url)?;
    let responses_url = resolve_codex_responses_endpoint(base_or_endpoint_url);
    let compact_url = resolve_codex_compact_endpoint(&responses_url);

    let (origin, responses_path) = split_endpoint_origin_and_path(&responses_url)?;
    let (compact_origin, compact_path) = split_endpoint_origin_and_path(&compact_url)?;
    if let Some(ref input_origin) = expected_origin {
        if origin != *input_origin || compact_origin != *input_origin {
            return Err(OpenAiError::InvalidConfig(
                "resolved Codex endpoint origin must match input base URL origin".to_owned(),
            ));
        }
    }
    if compact_origin != origin {
        return Err(OpenAiError::InvalidConfig(
            "Codex compaction endpoint origin must match Responses endpoint origin".to_owned(),
        ));
    }

    let mut prefixes = vec![responses_path];
    if !prefixes.contains(&compact_path) {
        prefixes.push(compact_path);
    }

    Ok(
        BrokerRegistrationSpec::bearer(PROVIDER_MODULE_ID, vec![origin])
            .with_allowed_path_prefixes(prefixes)
            .with_allowed_methods(vec!["POST".to_owned()])
            .with_max_redirect_policy(RedirectPolicy::DenyAll),
    )
}

/// Construct a fail-closed [`BrokerRegistrationSpec`] scoping an `openai-codex` `OAuth` credential
/// strictly to the resolved Codex `wham/usage` and `wham/rate-limit-reset-credits` endpoints
/// (`GET`/`POST`, `RedirectPolicy::DenyAll`, `Authorization: Bearer ` injection).
pub fn codex_quota_broker_registration_spec(
    base_url: &str,
) -> Result<BrokerRegistrationSpec, OpenAiError> {
    let expected_origin = validate_codex_registration_base_url(base_url)?;
    let usage_url = resolve_codex_usage_endpoint(base_url);
    let credits_url = resolve_codex_reset_credits_endpoint(base_url);
    let consume_url = resolve_codex_reset_credits_consume_endpoint(base_url);

    let (origin, usage_path) = split_endpoint_origin_and_path(&usage_url)?;
    let (credits_origin, credits_path) = split_endpoint_origin_and_path(&credits_url)?;
    let (consume_origin, consume_path) = split_endpoint_origin_and_path(&consume_url)?;
    if let Some(ref input_origin) = expected_origin {
        if origin != *input_origin
            || credits_origin != *input_origin
            || consume_origin != *input_origin
        {
            return Err(OpenAiError::InvalidConfig(
                "resolved Codex quota endpoint origin must match input base URL origin".to_owned(),
            ));
        }
    }
    if credits_origin != origin || consume_origin != origin {
        return Err(OpenAiError::InvalidConfig(
            "Codex quota endpoints must share a single origin".to_owned(),
        ));
    }

    let mut prefixes = vec![usage_path];
    for candidate in [credits_path, consume_path] {
        if !prefixes.contains(&candidate) {
            prefixes.push(candidate);
        }
    }

    Ok(
        BrokerRegistrationSpec::bearer(PROVIDER_MODULE_ID, vec![origin])
            .with_allowed_path_prefixes(prefixes)
            .with_allowed_methods(vec!["GET".to_owned(), "POST".to_owned()])
            .with_max_redirect_policy(RedirectPolicy::DenyAll),
    )
}

/// Validated non-secret fields extracted from a Codex `oms-auth` [`BrokeredCredentialHandle`] and
/// optional [`StoredCredentialMeta`].
pub(crate) struct ValidatedCodexBrokeredHandle {
    pub(crate) account_affinity: ProviderAccountAffinity,
    pub(crate) secret_handle: SecretHandleId,
    pub(crate) chatgpt_account_id: Option<ChatGptAccountId>,
}

/// Validate an `openai-codex` [`BrokeredCredentialHandle`] and optional [`StoredCredentialMeta`]
/// fail-closed (`R19`, `CS-34`, `CS-85`).
pub(crate) fn validate_codex_brokered_handle(
    handle: &BrokeredCredentialHandle,
    meta: Option<&StoredCredentialMeta>,
) -> Result<ValidatedCodexBrokeredHandle, OpenAiError> {
    if handle.provider != ProviderId::openai_codex() {
        return Err(OpenAiError::InvalidConfig(format!(
            "expected brokered handle for `openai-codex`, got `{}`",
            handle.provider
        )));
    }
    if handle.provider_instance != PROVIDER_MODULE_ID {
        return Err(OpenAiError::InvalidConfig(format!(
            "expected brokered handle scoped to `{PROVIDER_MODULE_ID}`, got `{}`",
            handle.provider_instance
        )));
    }
    if !handle
        .credential_header
        .eq_ignore_ascii_case("authorization")
        || handle.credential_prefix.as_deref() != Some("Bearer ")
    {
        return Err(OpenAiError::InvalidConfig(
            "expected brokered handle configured for `authorization` with `Bearer ` prefix"
                .to_owned(),
        ));
    }
    if let Some(stored) = meta {
        if stored.id != handle.credential_id
            || stored.provider != handle.provider
            || stored.account_affinity != handle.account_affinity
            || stored.identity_key != handle.identity_key
        {
            return Err(OpenAiError::InvalidConfig(
                "stored credential metadata does not match brokered credential handle".to_owned(),
            ));
        }
    }
    let chatgpt_account_id = meta
        .and_then(|stored| stored.account_id.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ChatGptAccountId::new)
        .transpose()?;

    Ok(ValidatedCodexBrokeredHandle {
        account_affinity: handle.account_affinity.clone(),
        secret_handle: handle.secret_handle.clone(),
        chatgpt_account_id,
    })
}

impl CodexResponsesConfig {
    /// Build a [`CodexResponsesConfig`] from a brokered `oms-auth` [`BrokeredCredentialHandle`]
    /// and optional non-secret [`StoredCredentialMeta`] (`R19`).
    ///
    /// Fails closed if:
    /// - the handle does not belong to `ProviderId::openai_codex()`,
    /// - the handle is not scoped to [`PROVIDER_MODULE_ID`],
    /// - the handle is not configured for `authorization` with a `Bearer ` prefix,
    /// - `meta` is provided but does not match `handle` (`id`, `provider`, `account_affinity`,
    ///   `identity_key`), or
    /// - the resulting configuration fails [`Self::validate`].
    ///
    /// When `meta` carries an `account_id`, it is validated and bound as `chatgpt-account-id`.
    pub fn from_brokered_handle(
        model: impl Into<String>,
        handle: &BrokeredCredentialHandle,
        meta: Option<&StoredCredentialMeta>,
    ) -> Result<Self, OpenAiError> {
        let validated = validate_codex_brokered_handle(handle, meta)?;
        let mut config = Self::new(model, validated.account_affinity, validated.secret_handle);
        config.chatgpt_account_id = validated.chatgpt_account_id;
        config.validate()?;
        Ok(config)
    }
}

fn validate_codex_registration_base_url(raw: &str) -> Result<Option<String>, OpenAiError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must not contain ASCII control characters".to_owned(),
        ));
    }
    if raw.trim().is_empty() {
        return Ok(None);
    }
    let (origin, _path) = split_origin_and_path(raw)?;
    Ok(Some(origin))
}

fn split_endpoint_origin_and_path(url: &str) -> Result<(String, String), OpenAiError> {
    let (origin, path) = split_origin_and_path(url)?;
    if path == "/" {
        return Err(OpenAiError::InvalidConfig(
            "Codex broker registration endpoint must scope to a non-root path prefix".to_owned(),
        ));
    }
    Ok((origin, path))
}

fn split_origin_and_path(url: &str) -> Result<(String, String), OpenAiError> {
    if url.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must not contain ASCII control characters".to_owned(),
        ));
    }
    let trimmed = url.trim();
    if trimmed.bytes().any(|byte| byte <= 0x20 || byte == 0x7F) || trimmed.contains('\\') {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must not contain whitespace or backslash characters".to_owned(),
        ));
    }
    if trimmed.contains(['?', '#']) {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must not contain query or fragment components".to_owned(),
        ));
    }
    if contains_encoded_path_traversal(trimmed) {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must not contain percent-encoded path traversal sequences"
                .to_owned(),
        ));
    }
    let (scheme, remainder) = if let Some(rest) = trimmed.strip_prefix("https://") {
        ("https", rest)
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        ("http", rest)
    } else {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must start with https:// or http://".to_owned(),
        ));
    };
    let (authority, raw_path) = match remainder.find('/') {
        Some(slash_idx) => (
            remainder.get(..slash_idx).unwrap_or_default(),
            remainder.get(slash_idx..).unwrap_or_default(),
        ),
        None => (remainder, "/"),
    };
    if authority.is_empty() || authority.contains('@') {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must contain a valid host without embedded userinfo".to_owned(),
        ));
    }
    if !raw_path.starts_with('/') {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL must include a path starting with `/`".to_owned(),
        ));
    }
    if raw_path
        .split('/')
        .any(|segment| matches!(segment, "." | ".."))
    {
        return Err(OpenAiError::InvalidConfig(
            "Codex endpoint URL path must not contain `.` or `..` traversal segments".to_owned(),
        ));
    }
    Ok((format!("{scheme}://{authority}"), raw_path.to_owned()))
}
