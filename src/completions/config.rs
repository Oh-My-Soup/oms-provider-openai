//! Configuration and server dialect settings of the Chat Completions API.

use std::{fmt, str::FromStr};

use oms_contracts::{
    ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use oms_provider_support::RetryPolicy;
use serde::{Deserialize, Serialize};

use crate::{
    config::{DEFAULT_TIMEOUT_MS, PROVIDER_MODULE_ID, model_family},
    endpoint::resolve_chat_completions_endpoint,
    error::OpenAiError,
};

/// API family tag embedded in [`ReplayCompatibilityKey`] for `/v1/chat/completions`.
pub const OPENAI_CHAT_COMPLETIONS_API_FAMILY: &str = "openai_chat_completions";

/// Default `OpenAI` Chat Completions endpoint URL.
pub const DEFAULT_OPENAI_CHAT_COMPLETIONS_ENDPOINT: &str =
    "https://api.openai.com/v1/chat/completions";

/// Default prefix of the model compatibility class for [`OpenAiChatCompletionsConfig`]. The
/// [`model_family`] follows it.
pub const DEFAULT_CHAT_COMPAT_CLASS: &str = "openai-completions-v1";

/// Default encoding revision for [`OpenAiChatCompletionsConfig`].
pub const DEFAULT_CHAT_ENCODING_REV: &str = "chat-completions-v1";

/// Alias for [`ChatCompletionsCompat`].
pub type CompatOptions = ChatCompletionsCompat;

/// Wire field name used to cap output tokens on `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub enum MaxTokensField {
    /// `"max_tokens"` (vLLM, `SGLang`, `OpenRouter`, Ollama, `DeepSeek`, Qwen, classic `OpenAI`).
    #[default]
    #[serde(rename = "max_tokens")]
    MaxTokens,
    /// `"max_completion_tokens"` (strict `OpenAI` o-series / GPT-5 Chat Completions).
    #[serde(rename = "max_completion_tokens")]
    MaxCompletionTokens,
}

impl MaxTokensField {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MaxTokens => "max_tokens",
            Self::MaxCompletionTokens => "max_completion_tokens",
        }
    }
}

impl fmt::Display for MaxTokensField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MaxTokensField {
    type Err = OpenAiError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "max_tokens" => Ok(Self::MaxTokens),
            "max_completion_tokens" => Ok(Self::MaxCompletionTokens),
            other => Err(OpenAiError::InvalidConfig(format!(
                "unsupported maxTokensField `{other}`; expected `max_tokens` or `max_completion_tokens`"
            ))),
        }
    }
}

/// Dialect compatibility flags for OpenAI-compatible `/v1/chat/completions` servers
/// (vLLM, `SGLang`, `OpenRouter`, Ollama, `DeepSeek`, Qwen, and strict `OpenAI`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent public `compat` setting of the server dialect"
)]
pub struct ChatCompletionsCompat {
    /// When `false`, `MessageRole::Developer` and developer prompt contributions emit
    /// `"role": "system"` instead of `"developer"`.
    #[serde(default)]
    pub supports_developer_role: bool,
    /// Wire field name for maximum output tokens (`"max_tokens"` vs `"max_completion_tokens"`).
    #[serde(default)]
    pub max_tokens_field: MaxTokensField,
    /// Whether the backend supports reasoning effort selection.
    #[serde(default)]
    pub supports_reasoning_effort: bool,
    /// Whether to emit reasoning effort parameters when configured (populated from
    /// `compat.supportsReasoningEffort` in `models.yml`).
    #[serde(default)]
    pub include_reasoning_effort: bool,
    /// Optional thinking template dialect (e.g. `"qwen-chat-template"`, `"chat-template"`, `"qwen"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_format: Option<String>,
    /// Route effort into Qwen 3.8+ / Qwen4 `chat_template_kwargs.reasoning_effort`.
    #[serde(default)]
    pub qwen_template_reasoning_effort: bool,
    /// Emit `preserve_thinking: true` for Qwen KV-cache preservation when enabled.
    #[serde(default)]
    pub qwen_preserve_thinking: bool,
    /// Strip historical thinking blocks (`ContentBlock::Reasoning` and leading `<think>...</think>`)
    /// when replaying prior assistant turns.
    #[serde(default = "default_true")]
    pub strip_thinking_history: bool,
    /// Whether the server accepts `OpenAI`'s top-level `"store"` boolean.
    #[serde(default)]
    pub supports_store: bool,
    /// Whether the server accepts OpenAI-specific request fields such as `service_tier` and
    /// `prompt_cache_retention`.
    #[serde(default)]
    pub supports_openai_request_fields: bool,
    /// Tracks explicit opt-out via `with_supports_reasoning_effort(false)` or catalog
    /// `supportsReasoningEffort: false` so direct-endpoint `with_reasoning_effort(...)`
    /// never overrides an explicit disable.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    reasoning_effort_explicitly_disabled: bool,
}

const fn default_true() -> bool {
    true
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

impl Default for ChatCompletionsCompat {
    fn default() -> Self {
        Self {
            supports_developer_role: false,
            max_tokens_field: MaxTokensField::MaxTokens,
            supports_reasoning_effort: false,
            include_reasoning_effort: false,
            thinking_format: None,
            qwen_template_reasoning_effort: false,
            qwen_preserve_thinking: false,
            strip_thinking_history: true,
            supports_store: false,
            supports_openai_request_fields: false,
            reasoning_effort_explicitly_disabled: false,
        }
    }
}

impl ChatCompletionsCompat {
    /// Strict `OpenAI` `/v1/chat/completions` preset (`developer` role + `max_completion_tokens`).
    pub fn strict_openai() -> Self {
        Self {
            supports_developer_role: true,
            max_tokens_field: MaxTokensField::MaxCompletionTokens,
            supports_reasoning_effort: false,
            include_reasoning_effort: false,
            thinking_format: None,
            qwen_template_reasoning_effort: false,
            qwen_preserve_thinking: false,
            strip_thinking_history: true,
            supports_store: true,
            supports_openai_request_fields: true,
            reasoning_effort_explicitly_disabled: false,
        }
    }

    pub fn with_supports_developer_role(mut self, supports: bool) -> Self {
        self.supports_developer_role = supports;
        self
    }

    pub fn with_max_tokens_field(mut self, field: MaxTokensField) -> Self {
        self.max_tokens_field = field;
        self
    }

    pub fn with_supports_reasoning_effort(mut self, supports: bool) -> Self {
        self.set_supports_reasoning_effort(supports);
        self
    }

    pub fn with_include_reasoning_effort(mut self, include: bool) -> Self {
        self.set_include_reasoning_effort(include);
        self
    }

    pub(crate) const fn is_reasoning_effort_explicitly_disabled(&self) -> bool {
        self.reasoning_effort_explicitly_disabled
    }

    fn set_supports_reasoning_effort(&mut self, supports: bool) {
        self.supports_reasoning_effort = supports;
        self.include_reasoning_effort = supports;
        self.reasoning_effort_explicitly_disabled = !supports;
    }

    fn set_include_reasoning_effort(&mut self, include: bool) {
        self.include_reasoning_effort = include;
        if include {
            self.reasoning_effort_explicitly_disabled = false;
        } else if !self.supports_reasoning_effort {
            self.reasoning_effort_explicitly_disabled = true;
        }
    }

    pub fn with_thinking_format(mut self, format: Option<String>) -> Self {
        self.thinking_format = format;
        self
    }

    pub fn with_qwen_template_reasoning_effort(mut self, enabled: bool) -> Self {
        self.qwen_template_reasoning_effort = enabled;
        self
    }

    pub fn with_qwen_preserve_thinking(mut self, preserve: bool) -> Self {
        self.qwen_preserve_thinking = preserve;
        self
    }

    pub fn with_strip_thinking_history(mut self, strip: bool) -> Self {
        self.strip_thinking_history = strip;
        self
    }

    pub fn with_supports_store(mut self, supports: bool) -> Self {
        self.supports_store = supports;
        self
    }

    pub fn with_supports_openai_request_fields(mut self, supports: bool) -> Self {
        self.supports_openai_request_fields = supports;
        self
    }
}

/// Configuration for [`crate::OpenAiChatCompletionsProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] rather than raw API keys or bearer tokens
/// (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiChatCompletionsConfig {
    /// Resolved target `/v1/chat/completions` endpoint URL.
    pub endpoint_url: String,
    /// Default model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes!).
    pub secret_handle: SecretHandleId,
    /// Dialect compatibility settings.
    #[serde(default)]
    pub compat: ChatCompletionsCompat,
    /// Prefix of the model compatibility class in [`ReplayCompatibilityKey`]. The
    /// [`model_family`] follows it.
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional requested thinking / reasoning effort (`"low"`, `"medium"`, `"high"`, `"xhigh"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    /// Optional explicit output token ceiling emitted under `compat.max_tokens_field`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system/developer instructions override prepended to `messages`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Limit in milliseconds for the response headers and for each pause in the response body.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Whether to include `"stream_options": { "include_usage": true }` when streaming.
    #[serde(default = "default_true")]
    pub include_stream_usage: bool,
    /// Optional `"store"` flag (only emitted when `compat.supports_store` is `true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_completions: Option<bool>,
    /// Bounded pre-delta transient HTTP and empty-completion retry policy.
    #[serde(default)]
    pub retry_policy: RetryPolicy,
}

impl OpenAiChatCompletionsConfig {
    /// Create a new configuration with secure defaults (`RedirectPolicy::DenyAll`,
    /// SSE streaming enabled, opaque [`SecretHandleId`], resolved `/chat/completions` URL).
    pub fn new(
        base_or_endpoint_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        let raw_url = base_or_endpoint_url.into();
        let endpoint_url = resolve_chat_completions_endpoint(&raw_url);
        Self {
            endpoint_url,
            model: model.into(),
            account_affinity,
            secret_handle,
            compat: ChatCompletionsCompat::default(),
            compat_class: DEFAULT_CHAT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_CHAT_ENCODING_REV.to_owned(),
            reasoning_effort: None,
            max_output_tokens: None,
            instructions_override: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            stream: true,
            include_stream_usage: true,
            store_completions: None,
            retry_policy: RetryPolicy::default(),
        }
    }

    pub fn with_compat(mut self, compat: ChatCompletionsCompat) -> Self {
        self.compat = compat;
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    /// Set the requested reasoning effort.
    ///
    /// When an active effort (non-empty and not `"off"` / `"none"` / `"disabled"`) is explicitly
    /// configured on a direct endpoint whose `compat` has not explicitly disabled
    /// `supports_reasoning_effort`, this also enables `compat.supports_reasoning_effort` and
    /// `compat.include_reasoning_effort` so `"reasoning_effort"` is serialized on the wire.
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        let effort_str = effort.into();
        let trimmed = effort_str.trim();
        let is_disabled = trimmed.is_empty()
            || matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "none" | "off" | "disabled"
            );
        if !is_disabled && !self.compat.is_reasoning_effort_explicitly_disabled() {
            self.compat.supports_reasoning_effort = true;
            self.compat.include_reasoning_effort = true;
        }
        self.reasoning_effort = Some(effort_str);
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

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_include_stream_usage(mut self, include_usage: bool) -> Self {
        self.include_stream_usage = include_usage;
        self
    }

    pub fn with_store_completions(mut self, store: Option<bool>) -> Self {
        self.store_completions = store;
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
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(OpenAiError::InvalidConfig(
                    "OpenAI Chat Completions provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s, for the
    /// default model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for(&self.model)
    }

    /// The [`ReplayCompatibilityKey`] of requests to `model`.
    pub fn compatibility_key_for(&self, model: &str) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OPENAI_CHAT_COMPLETIONS_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}/{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}
