//! Configuration and validated typed identities for [`crate::CodexResponsesProvider`].

use std::{fmt, str::FromStr};

use oms_contracts::{
    CacheRetention, ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey,
    SecretHandleId, ServiceTier,
};
use oms_provider_support::RetryPolicy;
use serde::{Deserialize, Deserializer, Serialize};

use super::{CODEX_CLIENT_VERSION, CODEX_ORIGINATOR, codex_headers, codex_routing_hint};
use crate::{
    config::{
        DEFAULT_CODEX_RESPONSES_ENDPOINT, DEFAULT_TIMEOUT_MS, PROVIDER_MODULE_ID,
        map_openai_service_tier, model_family,
    },
    endpoint::{resolve_codex_compact_endpoint, resolve_codex_responses_endpoint},
    error::OpenAiError,
};

/// API family tag embedded in [`ReplayCompatibilityKey`] for `OpenAI` Codex Responses.
pub const OPENAI_CODEX_RESPONSES_API_FAMILY: &str = "openai_codex_responses";

/// Default prefix of the model compatibility class in [`ReplayCompatibilityKey`].
pub const DEFAULT_CODEX_COMPAT_CLASS: &str = "openai-codex-responses-v1";

/// Default encoding revision for [`CodexResponsesConfig`].
pub const DEFAULT_CODEX_ENCODING_REV: &str = "codex-responses-v1";

/// Maximum UTF-8 byte length for bounded Codex identity and metadata headers (`CS-37`).
pub const MAX_CODEX_HEADER_BYTES: usize = 256;

/// Maximum UTF-8 byte length for `x-oai-attestation` envelopes (`CS-37`).
pub const MAX_ATTESTATION_HEADER_BYTES: usize = 4_096;

/// Maximum number of additional `include` entries permitted on a Codex request (`CS-37`).
pub const MAX_EXTRA_INCLUDE_ITEMS: usize = 32;

/// Sentinel value returned in `ChatGPT` JWT residency claims when the workspace is not
/// region-pinned; Codex rejects `no_constraint` with HTTP 404, so it is omitted.
const CODEX_UNCONSTRAINED_RESIDENCY: &str = "no_constraint";

/// Validated `ChatGPT` workspace/account identifier sent in the `chatgpt-account-id` header
/// (`CS-27`, `CS-34`, `CS-54`).
///
/// Implements redacted [`fmt::Debug`] so account identifiers do not leak into debug logs.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct ChatGptAccountId(String);

impl ChatGptAccountId {
    /// Validate and construct a [`ChatGptAccountId`], rejecting empty values, surrounding
    /// whitespace, oversized strings, and ASCII control characters (preventing header injection).
    pub fn new(raw: impl Into<String>) -> Result<Self, OpenAiError> {
        let value = raw.into();
        if value.is_empty() || value.len() > MAX_CODEX_HEADER_BYTES {
            return Err(OpenAiError::InvalidConfig(format!(
                "chatgpt-account-id length must be 1..={MAX_CODEX_HEADER_BYTES} bytes"
            )));
        }
        if value.trim() != value {
            return Err(OpenAiError::InvalidConfig(
                "chatgpt-account-id must not have leading or trailing whitespace".to_owned(),
            ));
        }
        if value.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
            return Err(OpenAiError::InvalidConfig(
                "chatgpt-account-id must not contain ASCII control characters".to_owned(),
            ));
        }
        Ok(Self(value))
    }

    /// Borrow the validated `chatgpt-account-id` string for HTTP header injection.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ChatGptAccountId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ChatGptAccountId(\"<redacted>\")")
    }
}

impl fmt::Display for ChatGptAccountId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for ChatGptAccountId {
    type Err = OpenAiError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        Self::new(raw)
    }
}

impl<'de> Deserialize<'de> for ChatGptAccountId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

/// A bounded, injection-safe value for Codex identity and routing headers.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct CodexHeaderValue(String);

impl CodexHeaderValue {
    pub fn new(raw: impl Into<String>) -> Result<Self, OpenAiError> {
        let value = raw.into();
        validate_header_token("Codex header value", &value)?;
        if value.trim() != value {
            return Err(OpenAiError::InvalidConfig(
                "Codex header value must not have leading or trailing whitespace".to_owned(),
            ));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for CodexHeaderValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        Self::new(raw).map_err(serde::de::Error::custom)
    }
}

/// Validated model value safe for the Codex routing-hint header.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct CodexModel(String);

impl CodexModel {
    pub fn new(raw: impl Into<String>) -> Result<Self, OpenAiError> {
        let mut value = raw.into();
        validate_codex_model(value.trim())?;
        if value.trim() != value {
            value = value.trim().to_owned();
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Reasoning summary style requested from the Codex Responses backend (`reasoning.summary`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodexReasoningSummary {
    /// Let the Codex backend choose the summary verbosity (`"auto"`).
    Auto,
    /// Concise reasoning summary (`"concise"`).
    Concise,
    /// Detailed reasoning summary (`"detailed"`).
    Detailed,
}

impl CodexReasoningSummary {
    /// Canonical lowercase wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Concise => "concise",
            Self::Detailed => "detailed",
        }
    }
}

impl fmt::Display for CodexReasoningSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Output verbosity hint forwarded via `text.verbosity` on Codex Responses requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodexTextVerbosity {
    Low,
    Medium,
    High,
}

impl CodexTextVerbosity {
    /// Canonical lowercase wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

impl fmt::Display for CodexTextVerbosity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for [`crate::CodexResponsesProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] for the brokered `ChatGPT` `OAuth` access token
/// and NEVER stores raw access or refresh tokens (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexResponsesConfig {
    /// Target `OpenAI` Codex Responses endpoint URL
    /// (defaults to [`DEFAULT_CODEX_RESPONSES_ENDPOINT`]).
    pub endpoint_url: String,
    /// Optional explicit remote compaction endpoint override. When unset, resolved from
    /// [`Self::endpoint_url`] via [`resolve_codex_compact_endpoint`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_endpoint_url: Option<String>,
    /// Default model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`] and broker [`oms_contracts::CredentialScope`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered `OAuth` access-token handle (NEVER raw bearer token bytes!).
    pub secret_handle: SecretHandleId,
    /// Optional `ChatGPT` account/workspace ID sent as `chatgpt-account-id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chatgpt_account_id: Option<ChatGptAccountId>,
    /// Optional enterprise workspace residency sent as `x-openai-internal-codex-residency`.
    /// Values equal to `"no_constraint"` are automatically treated as unconstrained (`None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residency: Option<CodexHeaderValue>,
    /// Client originator header (`originator`, defaults to [`CODEX_ORIGINATOR`]).
    #[serde(default = "default_originator")]
    pub originator: CodexHeaderValue,
    /// Pinned Codex client version header (`version`, defaults to [`CODEX_CLIENT_VERSION`]).
    #[serde(default = "default_client_version")]
    pub client_version: CodexHeaderValue,
    /// Prefix of the model compatibility class in [`ReplayCompatibilityKey`].
    #[serde(default = "default_compat_class")]
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    #[serde(default = "default_encoding_rev")]
    pub encoding_rev: String,
    /// Optional base instructions merged into Codex `instructions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Optional reasoning effort (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional reasoning summary verbosity (`"auto"`, `"concise"`, `"detailed"`). Defaults to
    /// `Some(CodexReasoningSummary::Auto)` so Codex emits reasoning summaries whenever reasoning
    /// effort is active; set to `None` to omit `reasoning.summary`.
    #[serde(default = "default_reasoning_summary")]
    pub reasoning_summary: Option<CodexReasoningSummary>,
    /// Optional response verbosity (`text.verbosity`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_verbosity: Option<CodexTextVerbosity>,
    /// Additional `include` fields merged with `"reasoning.encrypted_content"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_include: Vec<String>,
    /// Opt-in Responses Lite wire shape (moves instructions and tools into leading developer items
    /// and sends `x-openai-internal-codex-responses-lite: true`).
    #[serde(default)]
    pub responses_lite: bool,
    /// Default serving latency tier applied when per-request `ModelRequestOptions` leave
    /// `service_tier` at [`ServiceTier::Default`].
    #[serde(default)]
    pub service_tier: ServiceTier,
    /// Default prompt-cache retention policy applied when per-request `ModelRequestOptions` leave
    /// `cache_retention` at [`CacheRetention::Default`].
    #[serde(default)]
    pub cache_retention: CacheRetention,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Limit in milliseconds for response headers and each pause in the response body.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Bounded pre-delta transient HTTP and empty-completion retry policy.
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

fn default_originator() -> CodexHeaderValue {
    CodexHeaderValue(CODEX_ORIGINATOR.to_owned())
}

fn default_client_version() -> CodexHeaderValue {
    CodexHeaderValue(CODEX_CLIENT_VERSION.to_owned())
}

fn default_compat_class() -> String {
    DEFAULT_CODEX_COMPAT_CLASS.to_owned()
}

fn default_encoding_rev() -> String {
    DEFAULT_CODEX_ENCODING_REV.to_owned()
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default for Option<CodexReasoningSummary>"
)]
const fn default_reasoning_summary() -> Option<CodexReasoningSummary> {
    Some(CodexReasoningSummary::Auto)
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

impl CodexResponsesConfig {
    /// Create a configuration targeting the official [`DEFAULT_CODEX_RESPONSES_ENDPOINT`] with
    /// fail-closed defaults (`RedirectPolicy::DenyAll`, opaque [`SecretHandleId`]).
    pub fn new(
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self::with_endpoint(
            DEFAULT_CODEX_RESPONSES_ENDPOINT,
            model,
            account_affinity,
            secret_handle,
        )
    }

    /// Create a configuration targeting a custom base URL or explicit `/codex/responses` endpoint
    /// (resolved via [`resolve_codex_responses_endpoint`]).
    pub fn with_endpoint(
        base_or_endpoint_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        let raw_url = base_or_endpoint_url.into();
        let endpoint_url = resolve_codex_responses_endpoint(&raw_url);
        Self {
            endpoint_url,
            compact_endpoint_url: None,
            model: model.into(),
            account_affinity,
            secret_handle,
            chatgpt_account_id: None,
            residency: None,
            originator: default_originator(),
            client_version: default_client_version(),
            compat_class: DEFAULT_CODEX_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_CODEX_ENCODING_REV.to_owned(),
            instructions_override: None,
            reasoning_effort: None,
            reasoning_summary: Some(CodexReasoningSummary::Auto),
            text_verbosity: None,
            extra_include: Vec::new(),
            responses_lite: false,
            service_tier: ServiceTier::Default,
            cache_retention: CacheRetention::Default,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            retry_policy: RetryPolicy::default(),
        }
    }

    /// Set the explicit `chatgpt-account-id` workspace/account header value.
    pub fn with_chatgpt_account_id(mut self, account_id: ChatGptAccountId) -> Self {
        self.chatgpt_account_id = Some(account_id);
        self
    }

    /// Override the remote compaction endpoint URL (`/responses/compact`).
    pub fn with_compact_endpoint_url(mut self, endpoint_url: impl Into<String>) -> Self {
        self.compact_endpoint_url = Some(endpoint_url.into());
        self
    }

    /// Set the optional enterprise data residency header (`x-openai-internal-codex-residency`).
    ///
    /// A `"no_constraint"` sentinel or blank string clears residency so the header is omitted.
    pub fn with_residency(mut self, residency: impl Into<String>) -> Result<Self, OpenAiError> {
        let raw = residency.into();
        if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7f) {
            return Err(OpenAiError::InvalidConfig(
                "residency must not contain ASCII control characters".to_owned(),
            ));
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(CODEX_UNCONSTRAINED_RESIDENCY) {
            self.residency = None;
        } else {
            self.residency = Some(CodexHeaderValue::new(trimmed)?);
        }
        Ok(self)
    }

    /// Override the `originator` header value.
    pub fn with_originator(mut self, originator: impl Into<String>) -> Result<Self, OpenAiError> {
        let originator = originator.into();
        validate_header_token("originator", &originator)?;
        self.originator = CodexHeaderValue::new(originator.trim())?;
        Ok(self)
    }

    /// Override the `version` header value.
    pub fn with_client_version(mut self, version: impl Into<String>) -> Result<Self, OpenAiError> {
        let version = version.into();
        validate_header_token("client_version", &version)?;
        self.client_version = CodexHeaderValue::new(version.trim())?;
        Ok(self)
    }

    /// Override the model compatibility class prefix in [`ReplayCompatibilityKey`].
    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    /// Override the encoding revision in [`ReplayCompatibilityKey`].
    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    /// Set base system instructions merged into Codex `instructions`.
    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    /// Set reasoning effort (`"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`).
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Set or disable `reasoning.summary`.
    pub const fn with_reasoning_summary(mut self, summary: Option<CodexReasoningSummary>) -> Self {
        self.reasoning_summary = summary;
        self
    }

    /// Set `text.verbosity`.
    pub const fn with_text_verbosity(mut self, verbosity: CodexTextVerbosity) -> Self {
        self.text_verbosity = Some(verbosity);
        self
    }

    /// Set additional `include` field names merged alongside `"reasoning.encrypted_content"`.
    pub fn with_extra_include(mut self, extra_include: Vec<String>) -> Self {
        self.extra_include = extra_include;
        self
    }

    /// Enable or disable the Responses Lite wire rewrite.
    pub const fn with_responses_lite(mut self, enabled: bool) -> Self {
        self.responses_lite = enabled;
        self
    }

    /// Configure the default [`ServiceTier`] (`Fast` -> `"priority"`, `UltraFast` ->
    /// `"ultrafast"`, `Slow` -> `"flex"`).
    pub const fn with_service_tier(mut self, service_tier: ServiceTier) -> Self {
        self.service_tier = service_tier;
        self
    }

    /// Configure the default [`CacheRetention`] (`Ephemeral` -> `"in_memory"`, `Persistent` ->
    /// `"24h"`).
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.cache_retention = cache_retention;
        self
    }

    /// Override the redirect reauthorization policy (`DenyAll` or `SameOriginOnly` only).
    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    /// Override the HTTP request and chunk-pause timeout in milliseconds.
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Override the bounded pre-delta [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Resolve the effective remote compaction endpoint URL.
    pub fn effective_compact_endpoint(&self) -> String {
        match self
            .compact_endpoint_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            Some(explicit) => explicit.to_owned(),
            None => resolve_codex_compact_endpoint(&self.endpoint_url),
        }
    }

    /// Return the validated workspace residency header value, omitting `"no_constraint"`.
    pub(crate) fn effective_residency(&self) -> Option<&str> {
        self.residency
            .as_ref()
            .map(CodexHeaderValue::as_str)
            .filter(|value| !value.eq_ignore_ascii_case(CODEX_UNCONSTRAINED_RESIDENCY))
    }

    /// Validate structural and security invariants of this configuration fail-closed (`CS-34`).
    pub fn validate(&self) -> Result<(), OpenAiError> {
        validate_http_url("endpoint_url", &self.endpoint_url)?;
        if let Some(compact_url) = self.compact_endpoint_url.as_deref() {
            validate_http_url("compact_endpoint_url", compact_url)?;
        }
        validate_codex_model(&self.model)?;
        validate_codex_routing_hint(&self.model, map_openai_service_tier(self.service_tier))?;
        if let Some(raw_effort) = self.reasoning_effort.as_deref() {
            match raw_effort.trim().to_ascii_lowercase().as_str() {
                "" | "off" | "disabled" | "none" | "minimal" | "low" | "medium" | "high"
                | "xhigh" | "max" => {}
                _ => {
                    return Err(OpenAiError::InvalidConfig(
                        "unsupported Codex reasoning_effort (expected none, minimal, low, medium, high, or xhigh)"
                            .to_owned(),
                    ));
                }
            }
        }
        if self.compat_class.trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.extra_include.len() > MAX_EXTRA_INCLUDE_ITEMS {
            return Err(OpenAiError::InvalidConfig(format!(
                "extra_include count {} exceeds maximum of {MAX_EXTRA_INCLUDE_ITEMS}",
                self.extra_include.len()
            )));
        }
        for include_item in &self.extra_include {
            if include_item.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
                return Err(OpenAiError::InvalidConfig(
                    "extra_include entries must not contain ASCII control characters".to_owned(),
                ));
            }
        }
        if self.timeout_ms == 0 {
            return Err(OpenAiError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(OpenAiError::InvalidConfig(
                    "OpenAI Codex provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s for the
    /// default model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for(&self.model)
    }

    /// Derive the [`ReplayCompatibilityKey`] of requests to `model`.
    pub fn compatibility_key_for(&self, model: &str) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OPENAI_CODEX_RESPONSES_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}/{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

fn validate_http_url(field: &str, raw: &str) -> Result<(), OpenAiError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} must not contain ASCII control characters"
        )));
    }
    let url = raw.trim();
    if url.is_empty() {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} must not be empty"
        )));
    }
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        // Never echo raw URLs because they can carry embedded credentials or tokens.
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} must start with https:// or http://"
        )));
    }
    Ok(())
}

pub(super) fn validate_header_token(field: &str, raw: &str) -> Result<(), OpenAiError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} must not contain ASCII control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_CODEX_HEADER_BYTES {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} length must be 1..={MAX_CODEX_HEADER_BYTES} bytes"
        )));
    }
    Ok(())
}

pub(super) fn validate_codex_model(raw: &str) -> Result<(), OpenAiError> {
    validate_header_token("model", raw)?;
    if raw.contains(';') {
        return Err(OpenAiError::InvalidConfig(
            "model must not contain `;` delimiter characters".to_owned(),
        ));
    }
    Ok(())
}

pub(super) fn validate_codex_routing_hint(
    model: &str,
    service_tier: Option<&str>,
) -> Result<String, OpenAiError> {
    validate_codex_model(model)?;
    if let Some(tier) = service_tier {
        if tier.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
            return Err(OpenAiError::InvalidConfig(
                "service_tier must not contain ASCII control characters".to_owned(),
            ));
        }
        if tier.contains(';') {
            return Err(OpenAiError::InvalidConfig(
                "service_tier must not contain `;` delimiter characters".to_owned(),
            ));
        }
    }
    let hint = codex_routing_hint(model, service_tier);
    if hint.len() > MAX_CODEX_HEADER_BYTES {
        return Err(OpenAiError::InvalidConfig(format!(
            "{} length must not exceed {MAX_CODEX_HEADER_BYTES} bytes",
            codex_headers::ROUTING_HINT
        )));
    }
    Ok(hint)
}
