//! Configuration of the Responses API provider (RFC-0001 §4.3, §4.4 Slot 1, R19), with the
//! epoch, clock and `LogicalCallId` items that both providers of this crate accept.

use oms_contracts::{
    CacheRetention, ContentDigest, ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey,
    SecretHandleId, ServiceTier,
};
pub use oms_provider_support::{LogicalCallIdAllocator, RetryPolicy};
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
};
use serde::{Deserialize, Serialize};

use crate::{endpoint::resolve_responses_compact_endpoint, error::OpenAiError};

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-openai";

/// Package version of `oms-provider-openai`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const OPENAI_RESPONSES_API_FAMILY: &str = "openai_responses";

/// Default `OpenAI` Responses API endpoint URL.
pub const DEFAULT_OPENAI_RESPONSES_ENDPOINT: &str = "https://api.openai.com/v1/responses";

/// Default `OpenAI` Codex Responses endpoint URL.
pub const DEFAULT_CODEX_RESPONSES_ENDPOINT: &str =
    "https://chatgpt.com/backend-api/codex/responses";

/// Default prefix of the model compatibility class in [`ReplayCompatibilityKey`]. The
/// [`model_family`] follows it.
pub const DEFAULT_COMPAT_CLASS: &str = "openai-responses-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "responses-v1";

/// Default limit in milliseconds for the response headers and for each pause in the response body.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default ephemeral continuation TTL in milliseconds (1 hour).
pub const DEFAULT_CONTINUATION_TTL_MS: u64 = 3_600_000;

/// Maximum wire length accepted by `OpenAI` for `prompt_cache_key` (`CS-37`).
pub const MAX_OPENAI_PROMPT_CACHE_KEY_LEN: usize = 64;

/// Map a canonical [`ServiceTier`] to the `OpenAI` wire `service_tier` value.
///
/// [`ServiceTier::Default`] omits the wire field so the provider applies its default lane.
pub const fn map_openai_service_tier(service_tier: ServiceTier) -> Option<&'static str> {
    match service_tier {
        ServiceTier::Default => None,
        ServiceTier::Fast => Some("priority"),
        ServiceTier::UltraFast => Some("ultrafast"),
        ServiceTier::Slow => Some("flex"),
    }
}

/// Parse a user-facing slash command or wire service-tier label (`/fast`, `priority`,
/// `/ultrafast`, `ultra_fast`, `/slow`, `flex`, `default`, `auto`) into a canonical
/// [`ServiceTier`], failing closed on unrecognized inputs (`CS-34`).
pub fn parse_openai_service_tier(raw: &str) -> Result<ServiceTier, OpenAiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "default" | "auto" | "normal" | "standard" => Ok(ServiceTier::Default),
        "fast" | "/fast" | "priority" => Ok(ServiceTier::Fast),
        "ultrafast" | "ultra_fast" | "ultra-fast" | "/ultrafast" => Ok(ServiceTier::UltraFast),
        "slow" | "/slow" | "flex" => Ok(ServiceTier::Slow),
        _ => Err(OpenAiError::InvalidConfig(
            "unsupported OpenAI service_tier (expected default, fast/priority, ultrafast, or slow/flex)"
                .to_owned(),
        )),
    }
}

/// Map a canonical [`CacheRetention`] to the `OpenAI` wire `prompt_cache_retention` value.
///
/// [`CacheRetention::Default`] omits the wire field so the provider applies its default retention.
pub const fn map_openai_cache_retention(cache_retention: CacheRetention) -> Option<&'static str> {
    match cache_retention {
        CacheRetention::Default => None,
        CacheRetention::Ephemeral => Some("in_memory"),
        CacheRetention::Persistent => Some("24h"),
    }
}
/// Map cache retention to the wire value accepted by `model`.
///
/// GPT-5.5 and newer models reject the legacy `"in_memory"` value and only accept `"24h"`;
/// ephemeral retention is therefore omitted for those models rather than sending an invalid
/// request.
pub fn map_openai_cache_retention_for_model(
    cache_retention: CacheRetention,
    model: &str,
) -> Option<&'static str> {
    match cache_retention {
        CacheRetention::Ephemeral if !model_supports_in_memory_cache(model) => None,
        other => map_openai_cache_retention(other),
    }
}

fn model_supports_in_memory_cache(model: &str) -> bool {
    let model = model.trim();
    let Some(prefix) = model.get(..4) else {
        return true;
    };
    if !prefix.eq_ignore_ascii_case("gpt-") {
        return true;
    }
    let version = model.get(4..).unwrap_or_default();
    let (Some(major), rest) = parse_decimal_prefix(version) else {
        return false;
    };
    if major != 5 {
        return major < 5;
    }
    let Some(rest) = rest.strip_prefix('.') else {
        return true;
    };
    let (Some(minor), _) = parse_decimal_prefix(rest) else {
        return false;
    };
    minor < 5
}

fn parse_decimal_prefix(raw: &str) -> (Option<u32>, &str) {
    let digit_len = raw.bytes().take_while(u8::is_ascii_digit).count();
    let (digits, rest) = raw.split_at_checked(digit_len).unwrap_or_default();
    let parsed = if digits.is_empty() {
        Some(0)
    } else {
        digits.parse().ok()
    };
    (parsed, rest)
}

/// Whether `endpoint_url` targets the first-party `OpenAI` API over HTTPS.
pub(crate) fn is_official_openai_endpoint(endpoint_url: &str) -> bool {
    if endpoint_url
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace() || ch == '\\')
    {
        return false;
    }
    let Some((scheme, remainder)) = endpoint_url.split_at_checked("https://".len()) else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("https://") {
        return false;
    }
    let authority = remainder.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port)) if !port.is_empty() && !port.contains(':') => (host, Some(port)),
        Some(_) => return false,
        None => (authority, None),
    };
    host.eq_ignore_ascii_case("api.openai.com") && port.is_none_or(|port| port == "443")
}

/// Parse a user-facing or wire cache retention label (`default`/`none`, `ephemeral`/`in_memory`,
/// `persistent`/`24h`) into a canonical [`CacheRetention`], failing closed on unknown values.
pub fn parse_openai_cache_retention(raw: &str) -> Result<CacheRetention, OpenAiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "default" | "auto" | "none" => Ok(CacheRetention::Default),
        "ephemeral" | "short" | "in_memory" | "in-memory" => Ok(CacheRetention::Ephemeral),
        "persistent" | "long" | "24h" => Ok(CacheRetention::Persistent),
        _ => Err(OpenAiError::InvalidConfig(
            "unsupported OpenAI cache_retention (expected default, ephemeral/in_memory, or persistent/24h)"
                .to_owned(),
        )),
    }
}

/// Normalize a prompt cache routing key to `OpenAI`'s 64-character `prompt_cache_key` wire limit.
///
/// Keys already within [`MAX_OPENAI_PROMPT_CACHE_KEY_LEN`] bytes are preserved verbatim; longer
/// keys are hashed deterministically to `pc_<61-hex-chars>` (64 ASCII bytes). Returns `None` for
/// blank inputs.
pub fn normalize_openai_prompt_cache_key(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= MAX_OPENAI_PROMPT_CACHE_KEY_LEN {
        return Some(trimmed.to_owned());
    }
    let digest = ContentDigest::sha256_of(trimmed.as_bytes());
    let prefix_len = MAX_OPENAI_PROMPT_CACHE_KEY_LEN.saturating_sub(3);
    let hex_slice = digest
        .as_hex()
        .get(..prefix_len)
        .unwrap_or_else(|| digest.as_hex());
    Some(format!("pc_{hex_slice}"))
}

/// Resolve the effective [`ServiceTier`] combining per-request [`oms_contracts::ModelRequestOptions`]
/// over a configured default (a non-`Default` per-request tier wins).
pub(crate) const fn resolve_effective_service_tier(
    config_default: ServiceTier,
    request_override: Option<ServiceTier>,
) -> ServiceTier {
    match request_override {
        Some(ServiceTier::Default) | None => config_default,
        Some(explicit) => explicit,
    }
}

/// Resolve the effective [`CacheRetention`] combining per-request
/// [`oms_contracts::ModelRequestOptions`] over a configured default.
pub(crate) const fn resolve_effective_cache_retention(
    config_default: CacheRetention,
    request_override: Option<CacheRetention>,
) -> CacheRetention {
    match request_override {
        Some(CacheRetention::Default) | None => config_default,
        Some(explicit) => explicit,
    }
}

/// Family of a model for [`ReplayCompatibilityKey`]: its name without the date of a snapshot, such
/// as `gpt-5.4` for `gpt-5.4-2026-03-05`.
///
/// Models with different names are different families, because encrypted reasoning of one model
/// need not be readable for another.
pub fn model_family(model: &str) -> String {
    const SNAPSHOT_DATE: &[u8] = b"-dddd-dd-dd";

    let mut family = model.trim().to_ascii_lowercase();
    if let Some((name, date)) = family
        .len()
        .checked_sub(SNAPSHOT_DATE.len())
        .and_then(|start| family.split_at_checked(start))
    {
        let is_date = date.bytes().zip(SNAPSHOT_DATE).all(|(byte, shape)| {
            if *shape == b'd' {
                byte.is_ascii_digit()
            } else {
                byte == *shape
            }
        });
        if is_date && !name.is_empty() {
            let family_len = name.len();
            family.truncate(family_len);
        }
    }
    family
}

/// Configuration for [`crate::OpenAiResponsesProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] rather than raw API keys or bearer
/// tokens (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiResponsesConfig {
    /// Target `OpenAI` / Codex Responses endpoint URL.
    pub endpoint_url: String,
    /// Optional explicit remote compaction endpoint override. When unset, resolved from
    /// [`Self::endpoint_url`] via [`resolve_responses_compact_endpoint`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_endpoint_url: Option<String>,
    /// Default model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes!).
    pub secret_handle: SecretHandleId,
    /// Prefix of the model compatibility class in [`ReplayCompatibilityKey`]. The
    /// [`model_family`] follows it.
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional explicit `max_output_tokens` ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system/developer instructions override sent via Responses `instructions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Limit in milliseconds for the response headers and for each pause in the response body.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional TTL in milliseconds for ephemeral [`oms_contracts::Continuation`] handles.
    #[serde(default = "default_continuation_ttl_ms")]
    pub continuation_ttl_ms: Option<u64>,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Optional `OpenAI` Responses `store` flag (`Some(true)` / `Some(false)` / `None` to omit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_responses: Option<bool>,
    /// Optional reasoning effort forwarded to `OpenAI` Responses (`"minimal"`, `"low"`,
    /// `"medium"`, `"high"`, `"xhigh"`). Values `"off"` / `"none"` / `"disabled"` omit
    /// the `"reasoning"` field on the wire.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Default serving latency tier applied when per-request `ModelRequestOptions` leave
    /// `service_tier` at [`ServiceTier::Default`].
    #[serde(default)]
    pub service_tier: ServiceTier,
    /// Default prompt-cache retention policy applied when per-request `ModelRequestOptions` leave
    /// `cache_retention` at [`CacheRetention::Default`].
    #[serde(default)]
    pub cache_retention: CacheRetention,
    /// Bounded pre-delta transient HTTP and empty-completion retry policy.
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default for the Option field continuation_ttl_ms"
)]
const fn default_continuation_ttl_ms() -> Option<u64> {
    Some(DEFAULT_CONTINUATION_TTL_MS)
}

const fn default_true() -> bool {
    true
}

impl OpenAiResponsesConfig {
    /// Create a new configuration with secure defaults (`RedirectPolicy::DenyAll`,
    /// SSE streaming enabled, opaque [`SecretHandleId`]).
    pub fn new(
        endpoint_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            compact_endpoint_url: None,
            model: model.into(),
            account_affinity,
            secret_handle,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            store_responses: None,
            reasoning_effort: None,
            service_tier: ServiceTier::Default,
            cache_retention: CacheRetention::Default,
            retry_policy: RetryPolicy::default(),
        }
    }

    /// Override the remote compaction endpoint URL (`/v1/responses/compact`).
    pub fn with_compact_endpoint_url(mut self, endpoint_url: impl Into<String>) -> Self {
        self.compact_endpoint_url = Some(endpoint_url.into());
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

    /// Resolve the effective remote compaction endpoint URL (`/v1/responses/compact`).
    pub fn effective_compact_endpoint(&self) -> String {
        match self
            .compact_endpoint_url
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            Some(explicit) => explicit.to_owned(),
            None => resolve_responses_compact_endpoint(&self.endpoint_url),
        }
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_continuation_ttl_ms(mut self, ttl_ms: Option<u64>) -> Self {
        self.continuation_ttl_ms = ttl_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_store_responses(mut self, store: Option<bool>) -> Self {
        self.store_responses = store;
        self
    }

    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), OpenAiError> {
        if self
            .endpoint_url
            .bytes()
            .any(|byte| byte < 0x20 || byte == 0x7F)
        {
            return Err(OpenAiError::InvalidConfig(
                "endpoint_url must not contain ASCII control characters".to_owned(),
            ));
        }
        let url = self.endpoint_url.trim();
        if url.is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "endpoint_url must not be empty".to_owned(),
            ));
        }
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            // The URL is not shown, because it can contain a password or a key.
            return Err(OpenAiError::InvalidConfig(
                "endpoint_url must start with https:// or http://".to_owned(),
            ));
        }
        if let Some(compact_raw) = self.compact_endpoint_url.as_deref() {
            if compact_raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
                return Err(OpenAiError::InvalidConfig(
                    "compact_endpoint_url must not contain ASCII control characters".to_owned(),
                ));
            }
            let compact_url = compact_raw.trim();
            if compact_url.is_empty() {
                return Err(OpenAiError::InvalidConfig(
                    "compact_endpoint_url must not be empty".to_owned(),
                ));
            }
            if !(compact_url.starts_with("https://") || compact_url.starts_with("http://")) {
                return Err(OpenAiError::InvalidConfig(
                    "compact_endpoint_url must start with https:// or http://".to_owned(),
                ));
            }
        }
        if self.model.trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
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
        if self.timeout_ms == 0 {
            return Err(OpenAiError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(OpenAiError::InvalidConfig(
                    "OpenAI Responses provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s
    /// and ephemeral `Continuation` validity (RFC-0001 §4.4 Slot 1), for the default model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for(&self.model)
    }

    /// The [`ReplayCompatibilityKey`] of requests to `model`.
    pub fn compatibility_key_for(&self, model: &str) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OPENAI_RESPONSES_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}/{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use oms_contracts::CacheRetention;

    use super::{is_official_openai_endpoint, map_openai_cache_retention_for_model};

    #[test]
    fn official_endpoint_requires_exact_https_origin() {
        for endpoint in [
            "https://api.openai.com",
            "HTTPS://API.OPENAI.COM/v1/responses",
            "https://api.openai.com:443/v1/chat/completions?trace=1",
        ] {
            assert!(is_official_openai_endpoint(endpoint), "{endpoint:?}");
        }

        for endpoint in [
            "http://api.openai.com/v1/responses",
            "https://api.openai.com:80/v1/responses",
            "https://api.openai.com:444/v1/responses",
            "https://api.openai.com.evil.example/v1/responses",
            "https://api.openai.com@evil.example/v1/responses",
            "https://user@api.openai.com/v1/responses",
            " https://api.openai.com/v1/responses",
            "https://api.openai.com/v1/responses ",
            "https://api.openai.com\\@evil.example/v1/responses",
            "https://api.openai.com/v1/responses\r\nX-Evil: 1",
        ] {
            assert!(!is_official_openai_endpoint(endpoint), "{endpoint:?}");
        }
    }

    #[test]
    fn overflowing_model_versions_disable_legacy_cache_retention() {
        for model in [
            "gpt-999999999999999999999999999999999999",
            "gpt-5.999999999999999999999999999999999999",
        ] {
            assert_eq!(
                map_openai_cache_retention_for_model(CacheRetention::Ephemeral, model),
                None
            );
        }
    }
}
