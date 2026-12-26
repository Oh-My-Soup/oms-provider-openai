//! `OpenAI` Codex (`ChatGPT` `OAuth`) Responses backend (RFC-0001 §4.3, §4.4 Slot 1,
//! R19, B4, B5).
//!
//! Activates [`crate::DEFAULT_CODEX_RESPONSES_ENDPOINT`] cleanly with:
//! - Strict brokered `OAuth` bearer isolation (`SecretHandleId` only — never raw tokens in struct
//!   fields or logs, `R19`, `CS-54`, `CS-56`).
//! - Validated `chatgpt-account-id` identity header, `x-codex-routing-hint`, `originator`,
//!   `version`, optional workspace residency header, and optional just-in-time `x-oai-attestation`
//!   provider.
//! - Dedicated Codex Responses request transformer (`instructions`, `store: false`, `stream: true`,
//!   `reasoning.effort`, `include: ["reasoning.encrypted_content", ...]`, optional Responses Lite
//!   shaping, encrypted reasoning verbatim replay, multimodal `input_image`, and strict rejection
//!   of unsupported sampling parameters).
//! - Codex remote compaction helper (`/responses/compact`) with `ReplayMode::NativeCompaction`
//!   attachment persistence.

mod compaction;
mod config;
mod provider;
mod transform;

use std::fmt;

use async_trait::async_trait;

pub use self::{
    compaction::{
        CodexCompactionItem, CodexCompactionOptions, CodexCompactionReplayPayload,
        CodexCompactionResult, EncodedCodexCompactionRequest, encode_codex_compaction_request,
        parse_codex_compaction_response,
    },
    config::{
        ChatGptAccountId, CodexHeaderValue, CodexModel, CodexReasoningSummary,
        CodexResponsesConfig, CodexTextVerbosity, DEFAULT_CODEX_COMPAT_CLASS,
        DEFAULT_CODEX_ENCODING_REV, MAX_ATTESTATION_HEADER_BYTES, MAX_CODEX_HEADER_BYTES,
        MAX_EXTRA_INCLUDE_ITEMS, OPENAI_CODEX_RESPONSES_API_FAMILY,
    },
    provider::CodexResponsesProvider,
    transform::{
        EncodedCodexRequest, compute_codex_projection_digest, effective_codex_model,
        encode_codex_responses_request, encode_codex_responses_request_with_options,
        normalize_codex_reasoning_effort, sanitize_codex_call_id,
    },
};
use crate::error::OpenAiError;

/// Pinned `OpenAI` Codex client version advertised via the `version` header.
pub const CODEX_CLIENT_VERSION: &str = "0.177.1";

/// Default `originator` header value sent on Codex `ChatGPT` `OAuth` requests.
pub const CODEX_ORIGINATOR: &str = "oms";

/// Canonical `OpenAI` Codex HTTP header names.
pub mod codex_headers {
    /// `ChatGPT` workspace/account identifier header (`chatgpt-account-id`).
    pub const ACCOUNT_ID: &str = "chatgpt-account-id";
    /// Client originator marker header (`originator`).
    pub const ORIGINATOR: &str = "originator";
    /// Pinned Codex client version header (`version`).
    pub const VERSION: &str = "version";
    /// Session / prompt-cache affinity header (`session-id`).
    pub const SESSION_ID: &str = "session-id";
    /// Client correlation identifier header (`x-client-request-id`).
    pub const CLIENT_REQUEST_ID: &str = "x-client-request-id";
    /// Just-in-time attestation envelope header (`x-oai-attestation`).
    pub const ATTESTATION: &str = "x-oai-attestation";
    /// Enterprise workspace data residency header (`x-openai-internal-codex-residency`).
    pub const RESIDENCY: &str = "x-openai-internal-codex-residency";
    /// Model and service-tier routing hint header (`x-codex-routing-hint`).
    pub const ROUTING_HINT: &str = "x-codex-routing-hint";
    /// Responses Lite wire-transport opt-in marker (`x-openai-internal-codex-responses-lite`).
    pub const RESPONSES_LITE: &str = "x-openai-internal-codex-responses-lite";
    /// Codex opt-in beta feature negotiation header (`x-codex-beta-features`).
    pub const BETA_FEATURES: &str = "x-codex-beta-features";
}

/// Build the `x-codex-routing-hint` header value (`model=<slug>` or
/// `model=<slug>;tier=<service_tier>`).
pub fn codex_routing_hint(model: &str, service_tier: Option<&str>) -> String {
    let trimmed_model = model.trim();
    match service_tier
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        Some(tier) => format!("model={trimmed_model};tier={tier}"),
        None => format!("model={trimmed_model}"),
    }
}

/// Validated, bounded `x-oai-attestation` envelope.
#[derive(Clone, PartialEq, Eq)]
pub struct CodexAttestationValue(String);

impl CodexAttestationValue {
    pub fn new(raw: impl Into<String>) -> Result<Self, OpenAiError> {
        let mut value = raw.into();
        validate_attestation_value(&value)?;
        if value.trim() != value {
            value = value.trim().to_owned();
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for CodexAttestationValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("CodexAttestationValue(\"<redacted>\")")
    }
}

/// Host integration boundary supplying optional just-in-time `x-oai-attestation` header values
/// for `ChatGPT` `OAuth` Codex requests (`CS-54`, `CS-56`).
#[async_trait]
pub trait CodexAttestationProvider: Send + Sync {
    /// Resolve an optional attestation header value for `account_id`.
    ///
    /// Returning `Ok(None)` omits the `x-oai-attestation` header cleanly.
    async fn attestation_header(
        &self,
        account_id: &ChatGptAccountId,
    ) -> Result<Option<CodexAttestationValue>, OpenAiError>;
}

/// Static attestation provider storing an attestation envelope with redacted [`fmt::Debug`].
#[derive(Clone, PartialEq, Eq)]
pub struct StaticCodexAttestationProvider {
    header_value: CodexAttestationValue,
}

impl StaticCodexAttestationProvider {
    /// Construct a validated [`StaticCodexAttestationProvider`] failing closed on empty,
    /// oversized, or control-character values (`CS-34`, `CS-37`).
    pub fn new(header_value: impl Into<String>) -> Result<Self, OpenAiError> {
        Ok(Self {
            header_value: CodexAttestationValue::new(header_value)?,
        })
    }
}

impl fmt::Debug for StaticCodexAttestationProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticCodexAttestationProvider")
            .field("header_value", &"<redacted>")
            .finish()
    }
}

#[async_trait]
impl CodexAttestationProvider for StaticCodexAttestationProvider {
    async fn attestation_header(
        &self,
        _account_id: &ChatGptAccountId,
    ) -> Result<Option<CodexAttestationValue>, OpenAiError> {
        Ok(Some(self.header_value.clone()))
    }
}

pub(crate) fn validate_attestation_value(raw: &str) -> Result<(), OpenAiError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(
            "x-oai-attestation value must not contain ASCII control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(OpenAiError::InvalidConfig(
            "x-oai-attestation value must not be empty".to_owned(),
        ));
    }
    if trimmed.len() > MAX_ATTESTATION_HEADER_BYTES {
        return Err(OpenAiError::InvalidConfig(format!(
            "x-oai-attestation value exceeds maximum length of {MAX_ATTESTATION_HEADER_BYTES} bytes"
        )));
    }
    Ok(())
}
