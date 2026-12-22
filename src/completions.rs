//! Pure-Rust `OpenAI` Chat Completions (`/v1/chat/completions`, `api: openai-completions`)
//! provider, compatibility dialect encoder, streaming `<think>...</think>` state-machine
//! splitter, and unified [`AnyOpenAiProvider`] wrapper (RFC-0001 §4.3, §4.4 Slot 1, R9–R11,
//! R19, B4, B5).

use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    fmt,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    BlobRef, CanonicalMessage, ConnectionEpoch, ContentBlock, ContentDigest, ExecutionOwner,
    HttpBrokerRequest, InjectionReceipt, LogicalCallId, MessageRole, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProjectionConstraints, PromptRegion, ProviderAccountAffinity,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult,
    RedirectPolicy, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, SecretHandleId,
    SpanRange, TokenUsage, ToolCallSpec, ToolDescriptor, ToolResultBlock, TurnId,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, DEFAULT_TIMEOUT_MS, EpochProvider, LogicalCallIdAllocator, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::{ContributionResolver, EncodeOptions, encode_tool_outcome},
    error::{MalformedCorrelationKind, OpenAiError, scrub_and_truncate_excerpt, scrub_credentials},
    parse::{
        MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, OpenAiCallCorrelation, ParseContext,
        is_sse_response, wire_index,
    },
    provider::OpenAiResponsesProvider,
};

/// API family tag embedded in [`ReplayCompatibilityKey`] for `/v1/chat/completions`.
pub const OPENAI_CHAT_COMPLETIONS_API_FAMILY: &str = "openai_chat_completions";

/// Default `OpenAI` Chat Completions endpoint URL.
pub const DEFAULT_OPENAI_CHAT_COMPLETIONS_ENDPOINT: &str =
    "https://api.openai.com/v1/chat/completions";

/// Default model compatibility class for [`OpenAiChatCompletionsConfig`].
pub const DEFAULT_CHAT_COMPAT_CLASS: &str = "openai-completions-v1";

/// Default encoding revision for [`OpenAiChatCompletionsConfig`].
pub const DEFAULT_CHAT_ENCODING_REV: &str = "chat-completions-v1";

/// Optional callback invoked with live thinking/reasoning deltas (`reasoning_content`,
/// `reasoning`, or content extracted from `<think>...</think>`).
pub type ThinkingCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Alias for [`ChatCompletionsCompat`].
pub type CompatOptions = ChatCompletionsCompat;

/// Discriminator selecting between `OpenAI` `/v1/responses` and `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiKind {
    Responses,
    ChatCompletions,
}

impl fmt::Display for OpenAiApiKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Responses => f.write_str("openai-responses"),
            Self::ChatCompletions => f.write_str("openai-completions"),
        }
    }
}

/// Resolve a base URL or full endpoint into the canonical `/v1/chat/completions` URL:
/// - If `base_url` ends with `/v1/chat/completions` (or `/chat/completions`), use as-is.
/// - If `base_url` ends with `/v1` (e.g. `https://llm.example.com/v1`), append `/chat/completions`.
/// - Otherwise append `/v1/chat/completions`.
pub fn resolve_chat_completions_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/v1/chat/completions") || trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Resolve a base URL or full endpoint into the canonical `/v1/responses` URL.
pub fn resolve_responses_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/responses") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/responses")
    } else {
        format!("{trimmed}/v1/responses")
    }
}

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

    pub(crate) fn set_supports_reasoning_effort(&mut self, supports: bool) {
        self.supports_reasoning_effort = supports;
        self.include_reasoning_effort = supports;
        self.reasoning_effort_explicitly_disabled = !supports;
    }

    pub(crate) fn set_include_reasoning_effort(&mut self, include: bool) {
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
}

/// Configuration for [`OpenAiChatCompletionsProvider`].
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
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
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
    /// Redirect reauthorization policy passed to [`HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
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

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), OpenAiError> {
        let url = self.endpoint_url.trim();
        if url.is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "endpoint_url must not be empty".to_owned(),
            ));
        }
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(OpenAiError::InvalidConfig(format!(
                "endpoint_url `{url}` must start with https:// or http://"
            )));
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

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OPENAI_CHAT_COMPLETIONS_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

// ============================================================================
// Streaming `<think>...</think>` Bounded-Holdback State-Machine Splitter
// ============================================================================

const THINK_OPEN_TAG: &str = "<think>";
const THINK_CLOSE_TAG: &str = "</think>";
const MAX_LEADING_WS_HOLDBACK: usize = 16;

/// Output of a single [`ThinkTagStreamSplitter::push`] or [`ThinkTagStreamSplitter::finish`] step.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThinkSplitChunk {
    /// Reasoning/thinking characters extracted from inside `<think>...</think>`.
    pub thinking_delta: String,
    /// User-visible prose characters strictly free of leading `<think>...</think>` markup.
    pub text_delta: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SplitterState {
    /// Inspecting leading bytes of `delta.content` to detect optional whitespace + `<think>`.
    DetectStart,
    /// Streaming inside `<think>...</think>`, holding back only proper prefixes of `</think>`.
    InThink,
    /// Skipping immediate `\r`/`\n` newlines right after `</think>` before visible prose.
    SkipPostThinkNewlines,
    /// Streaming user-visible prose with zero holdback.
    Visible,
}

/// Bounded-holdback streaming state machine separating leading `<think>...</think>` reasoning
/// blocks from user-visible `TextDelta` across arbitrary chunk boundaries (including 1-byte
/// and multi-byte UTF-8 splits across SSE deltas).
#[derive(Debug, Clone)]
pub struct ThinkTagStreamSplitter {
    state: SplitterState,
    buf: String,
    saw_think_block: bool,
}

impl Default for ThinkTagStreamSplitter {
    fn default() -> Self {
        Self::new()
    }
}

impl ThinkTagStreamSplitter {
    /// Maximum bytes ever held back in `DetectStart` (`16 + 6 = 22`) or `InThink` (`7`).
    pub const MAX_HOLDBACK_BYTES: usize = MAX_LEADING_WS_HOLDBACK + THINK_OPEN_TAG.len() - 1;

    pub fn new() -> Self {
        Self {
            state: SplitterState::DetectStart,
            buf: String::new(),
            saw_think_block: false,
        }
    }

    /// Maximum number of bytes that can ever remain buffered between `push` calls.
    pub const fn max_holdback_bytes() -> usize {
        Self::MAX_HOLDBACK_BYTES
    }

    /// Current number of bytes buffered in the lookahead holdback buffer.
    pub fn buffered_len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` if a `<think>` block was detected on this stream.
    pub const fn saw_think_block(&self) -> bool {
        self.saw_think_block
    }

    /// Feed the next `delta.content` fragment and emit all provably classified thinking and
    /// user-visible text characters immediately.
    #[expect(
        clippy::string_slice,
        reason = "`ws_len` is the byte length of the whitespace trimmed from `buf`, so it is a char boundary"
    )]
    pub fn push(&mut self, chunk: &str) -> ThinkSplitChunk {
        let mut out = ThinkSplitChunk::default();
        if chunk.is_empty() {
            return out;
        }

        let mut pending = chunk;
        while !pending.is_empty() {
            match self.state {
                SplitterState::DetectStart => {
                    self.buf.push_str(pending);
                    pending = "";

                    let trimmed = self.buf.trim_start_matches([' ', '\t', '\r', '\n']);
                    let ws_len = self.buf.len() - trimmed.len();

                    if trimmed.is_empty() {
                        if ws_len > MAX_LEADING_WS_HOLDBACK {
                            out.text_delta.push_str(&self.buf);
                            self.buf.clear();
                            self.state = SplitterState::Visible;
                        }
                        break;
                    }

                    if let Some(after_open) = trimmed.strip_prefix(THINK_OPEN_TAG) {
                        let remainder = after_open.to_owned();
                        self.buf.clear();
                        self.saw_think_block = true;
                        self.state = SplitterState::InThink;
                        if !remainder.is_empty() {
                            self.process_in_think(&remainder, &mut out);
                        }
                        break;
                    }

                    if THINK_OPEN_TAG.starts_with(trimmed) {
                        if ws_len > MAX_LEADING_WS_HOLDBACK {
                            // Too much leading whitespace before `<` — flush leading whitespace
                            //? No, keep prefix bounded by flushing excess leading whitespace
                            // while holding the potential `<think` prefix.
                            let prefix_copy = trimmed.to_owned();
                            out.text_delta.push_str(&self.buf[..ws_len]);
                            self.buf.clear();
                            self.buf.push_str(&prefix_copy);
                        }
                        break;
                    }

                    // Definitely does NOT begin with `<think>`. Flush everything as visible text.
                    out.text_delta.push_str(&self.buf);
                    self.buf.clear();
                    self.state = SplitterState::Visible;
                }

                SplitterState::InThink => {
                    let slice = pending;
                    pending = "";
                    self.process_in_think(slice, &mut out);
                }

                SplitterState::SkipPostThinkNewlines => {
                    let stripped = pending.trim_start_matches(['\r', '\n']);
                    if stripped.is_empty() {
                        pending = "";
                    } else {
                        self.state = SplitterState::Visible;
                        pending = stripped;
                    }
                }

                SplitterState::Visible => {
                    out.text_delta.push_str(pending);
                    pending = "";
                }
            }
        }

        debug_assert!(
            self.buf.len() <= Self::MAX_HOLDBACK_BYTES,
            "ThinkTagStreamSplitter holdback {} exceeded bound {}",
            self.buf.len(),
            Self::MAX_HOLDBACK_BYTES
        );
        out
    }

    #[expect(
        clippy::string_slice,
        reason = "indices come from `find` of the close tag or from a suffix length checked with `is_char_boundary`"
    )]
    fn process_in_think(&mut self, incoming: &str, out: &mut ThinkSplitChunk) {
        self.buf.push_str(incoming);
        if let Some(close_idx) = self.buf.find(THINK_CLOSE_TAG) {
            if close_idx > 0 {
                out.thinking_delta.push_str(&self.buf[..close_idx]);
            }
            let after_close = self.buf[close_idx + THINK_CLOSE_TAG.len()..].to_owned();
            self.buf.clear();
            self.state = SplitterState::SkipPostThinkNewlines;
            let stripped = after_close.trim_start_matches(['\r', '\n']);
            if !stripped.is_empty() {
                self.state = SplitterState::Visible;
                out.text_delta.push_str(stripped);
            }
            return;
        }

        // Compute longest suffix of `self.buf` that is a proper prefix of `</think>`.
        let holdback = longest_close_tag_prefix_suffix(&self.buf);
        let emit_end = self.buf.len() - holdback;
        if emit_end > 0 {
            out.thinking_delta.push_str(&self.buf[..emit_end]);
            let tail = self.buf[emit_end..].to_owned();
            self.buf.clear();
            self.buf.push_str(&tail);
        }
    }

    /// Flush any remaining held-back bytes at stream EOF.
    pub fn finish(&mut self) -> ThinkSplitChunk {
        let mut out = ThinkSplitChunk::default();
        match self.state {
            SplitterState::DetectStart => {
                if !self.buf.is_empty() {
                    out.text_delta.push_str(&self.buf);
                    self.buf.clear();
                }
            }
            SplitterState::InThink => {
                if !self.buf.is_empty() {
                    out.thinking_delta.push_str(&self.buf);
                    self.buf.clear();
                }
            }
            SplitterState::SkipPostThinkNewlines | SplitterState::Visible => {}
        }
        self.state = SplitterState::Visible;
        out
    }
}

fn longest_close_tag_prefix_suffix(text: &str) -> usize {
    let close_bytes = THINK_CLOSE_TAG.as_bytes();
    let max_k = text.len().min(close_bytes.len() - 1);
    for len in (1..=max_k).rev() {
        let split_at = text.len() - len;
        if text.is_char_boundary(split_at)
            && text.as_bytes().get(split_at..) == close_bytes.get(..len)
        {
            return len;
        }
    }
    0
}

/// Strip a leading `<think>...</think>` block (if present) from historical assistant text
/// when `compat.strip_thinking_history` is enabled.
pub fn strip_leading_think_tags(text: &str) -> String {
    let mut splitter = ThinkTagStreamSplitter::new();
    let mut visible = splitter.push(text).text_delta;
    visible.push_str(&splitter.finish().text_delta);
    visible
}

// ============================================================================
// Request Encoding (`/v1/chat/completions`)
// ============================================================================

/// Output of [`encode_chat_completions_request`] / [`encode_chat_completions_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedChatCompletionsRequest {
    /// Serialized `/v1/chat/completions` JSON request body.
    pub body: Value,
    /// Projection digest covering all canonical messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection.
    pub compatibility_key: ReplayCompatibilityKey,
}

/// Resolve the effective model name for a Chat Completions request (`plan.model` falls back to `config.model`).
pub fn effective_chat_model<'a>(
    config: &'a OpenAiChatCompletionsConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Map a canonical [`ToolDescriptor`] to an `OpenAI` Chat Completions function tool definition:
/// `{ "type": "function", "function": { "name", "description", "parameters" } }`.
pub fn encode_chat_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": desc.tool_id,
            "description": desc.description,
            "parameters": desc.input_schema_json,
        }
    })
}

/// Deterministically compute the projection digest for `covered_entries` under
/// [`OpenAiChatCompletionsConfig`].
pub fn compute_chat_projection_digest(
    config: &OpenAiChatCompletionsConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    let compat_key = config.compatibility_key();
    let model = effective_chat_model(config, plan);

    let msg_by_id: HashMap<u64, &CanonicalMessage> = plan
        .messages
        .iter()
        .map(|message| (message.entry_id, message))
        .collect();

    let covered_msgs: Vec<Value> = covered_entries
        .iter()
        .filter_map(|id| msg_by_id.get(id))
        .map(|msg| {
            let receipt_fingerprints: Vec<Value> = msg
                .injection_receipts
                .iter()
                .map(receipt_immutable_fingerprint)
                .collect();
            json!({
                "entry_id": msg.entry_id,
                "parent_entry_id": msg.parent_entry_id,
                "role": msg.role,
                "content": msg.content,
                "receipts": receipt_fingerprints,
            })
        })
        .collect();

    let tools_fingerprint: Vec<Value> = plan
        .tools
        .iter()
        .map(|tool| {
            json!({
                "tool_id": tool.tool_id,
                "description": tool.description,
                "input_schema_json": tool.input_schema_json,
            })
        })
        .collect();

    let mut prefix_receipts: Vec<&InjectionReceipt> = plan
        .rendered_contributions
        .iter()
        .filter(|receipt| {
            matches!(
                receipt.placement,
                PromptRegion::SystemInstructions
                    | PromptRegion::ToolDefs
                    | PromptRegion::SessionStartMemory
                    | PromptRegion::CompactionEpoch
            )
        })
        .collect();
    prefix_receipts.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });
    let receipts_fingerprint: Vec<Value> = prefix_receipts
        .into_iter()
        .map(receipt_immutable_fingerprint)
        .collect();

    let canonical_payload = json!({
        "compatibility_key": compat_key,
        "model": model,
        "instructions_override": config.instructions_override,
        "compat": config.compat,
        "tools": tools_fingerprint,
        "prefix_contributions": receipts_fingerprint,
        "messages": covered_msgs,
    });

    let bytes = serde_json::to_vec(&canonical_payload).unwrap_or_default();
    ContentDigest::sha256_of(&bytes)
}

fn receipt_immutable_fingerprint(receipt: &InjectionReceipt) -> Value {
    json!({
        "injection_id": receipt.injection_id,
        "module_digest": receipt.module_digest,
        "config_digest": receipt.config_digest,
        "renderer_version": receipt.renderer_version,
        "placement": receipt.placement,
        "ordering_key": receipt.ordering_key,
        "rendered_content_digest": receipt.rendered_content_digest,
        "visibility_scope": receipt.visibility_scope,
    })
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenAI` Chat Completions JSON request.
pub fn encode_chat_completions_request(
    config: &OpenAiChatCompletionsConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedChatCompletionsRequest, OpenAiError> {
    encode_chat_completions_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenAI` Chat Completions JSON request
/// with explicit encoding options (optional contribution resolver).
pub fn encode_chat_completions_request_with_options(
    config: &OpenAiChatCompletionsConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedChatCompletionsRequest, OpenAiError> {
    config.validate()?;

    let compat_key = config.compatibility_key();
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let next_projection_digest = compute_chat_projection_digest(config, plan, &covered_entries);

    // Build global lookup of host-owned LogicalCallId -> ProviderCallId across canonical history.
    let mut call_id_by_logical: HashMap<LogicalCallId, ProviderCallId> = HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    if let Some(ref native_id) = spec.provider_call_id {
                        call_id_by_logical.insert(spec.logical_call_id, native_id.clone());
                    }
                }
            }
        }
    }

    // Collect embedded injection IDs so frozen contributions are never duplicated.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let (system_contributions, developer_contributions) =
        collect_chat_contributions(plan, &embedded_injection_ids, options.contribution_resolver);

    let dev_or_sys_role = if config.compat.supports_developer_role {
        "developer"
    } else {
        "system"
    };

    let mut wire_messages: Vec<Value> = Vec::new();

    // Prepend instructions_override + SystemInstructions contributions.
    if let Some(instr) = build_combined_instructions(
        config.instructions_override.as_deref(),
        &system_contributions,
    ) {
        wire_messages.push(json!({
            "role": dev_or_sys_role,
            "content": instr,
        }));
    }

    // Prepend non-embedded developer/memory prompt contributions.
    for contribution_text in developer_contributions {
        if !contribution_text.is_empty() {
            wire_messages.push(json!({
                "role": dev_or_sys_role,
                "content": contribution_text,
            }));
        }
    }

    // Encode full canonical transcript.
    encode_chat_message_slice(
        &plan.messages,
        &config.compat,
        &call_id_by_logical,
        &mut wire_messages,
    )?;

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(effective_chat_model(config, plan).to_owned()),
    );
    body.insert("messages".to_owned(), Value::Array(wire_messages));
    body.insert("stream".to_owned(), Value::Bool(config.stream));

    if config.stream && config.include_stream_usage {
        body.insert(
            "stream_options".to_owned(),
            json!({ "include_usage": true }),
        );
    }

    if let Some(max_tokens) = config.max_output_tokens {
        body.insert(
            config.compat.max_tokens_field.as_str().to_owned(),
            json!(max_tokens),
        );
    }

    if config.compat.supports_store {
        if let Some(store) = config.store_completions {
            body.insert("store".to_owned(), Value::Bool(store));
        }
    }

    encode_reasoning_compat_fields(config, &mut body);

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> =
            plan.tools.iter().map(encode_chat_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok(EncodedChatCompletionsRequest {
        body: Value::Object(body),
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
    })
}

fn encode_reasoning_compat_fields(
    config: &OpenAiChatCompletionsConfig,
    body: &mut Map<String, Value>,
) {
    let compat = &config.compat;
    let raw_effort = config
        .reasoning_effort
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let is_disabled = raw_effort.is_some_and(|effort| {
        matches!(
            effort.to_ascii_lowercase().as_str(),
            "none" | "off" | "disabled"
        )
    });

    match compat.thinking_format.as_deref() {
        Some("qwen-chat-template" | "chat-template") => {
            let mut kwargs = Map::new();
            if compat.qwen_preserve_thinking {
                kwargs.insert("preserve_thinking".to_owned(), Value::Bool(true));
            }
            if is_disabled {
                kwargs.insert("enable_thinking".to_owned(), Value::Bool(false));
            } else if raw_effort.is_some()
                || compat.supports_reasoning_effort
                || compat.include_reasoning_effort
            {
                kwargs.insert("enable_thinking".to_owned(), Value::Bool(true));
                if compat.qwen_template_reasoning_effort
                    && (compat.include_reasoning_effort
                        || compat.supports_reasoning_effort
                        || raw_effort.is_some())
                {
                    if let Some(eff) = raw_effort {
                        kwargs.insert("reasoning_effort".to_owned(), Value::String(eff.to_owned()));
                    }
                }
            }
            if !kwargs.is_empty() {
                body.insert("chat_template_kwargs".to_owned(), Value::Object(kwargs));
            }
        }
        Some("qwen") => {
            if compat.qwen_preserve_thinking {
                body.insert("preserve_thinking".to_owned(), Value::Bool(true));
            }
            if is_disabled {
                body.insert("enable_thinking".to_owned(), Value::Bool(false));
            } else if raw_effort.is_some()
                || compat.supports_reasoning_effort
                || compat.include_reasoning_effort
            {
                body.insert("enable_thinking".to_owned(), Value::Bool(true));
                if compat.qwen_template_reasoning_effort {
                    if let Some(eff) = raw_effort {
                        body.insert("reasoning_effort".to_owned(), Value::String(eff.to_owned()));
                        let mut kwargs = Map::new();
                        if compat.qwen_preserve_thinking {
                            kwargs.insert("preserve_thinking".to_owned(), Value::Bool(true));
                        }
                        kwargs.insert("reasoning_effort".to_owned(), Value::String(eff.to_owned()));
                        body.insert("chat_template_kwargs".to_owned(), Value::Object(kwargs));
                    }
                }
            }
        }
        _ => {
            if (compat.include_reasoning_effort || compat.supports_reasoning_effort) && !is_disabled
            {
                if let Some(eff) = raw_effort {
                    let normalized = normalize_openai_reasoning_effort(eff);
                    body.insert(
                        "reasoning_effort".to_owned(),
                        Value::String(normalized.to_owned()),
                    );
                }
            }
        }
    }
}

fn normalize_openai_reasoning_effort(effort: &str) -> &'static str {
    match effort.to_ascii_lowercase().as_str() {
        "minimal" | "low" => "low",
        "high" | "xhigh" | "max" => "high",
        _ => "medium",
    }
}

fn collect_chat_contributions(
    plan: &ProviderRequestPlan,
    embedded_injection_ids: &HashSet<&str>,
    resolver: Option<&dyn ContributionResolver>,
) -> (Vec<String>, Vec<String>) {
    let Some(resolver) = resolver else {
        return (Vec::new(), Vec::new());
    };

    let mut ordered: Vec<&InjectionReceipt> = plan.rendered_contributions.iter().collect();
    ordered.sort_by(|left, right| {
        (
            left.placement,
            left.ordering_key.as_str(),
            left.injection_id.as_str(),
        )
            .cmp(&(
                right.placement,
                right.ordering_key.as_str(),
                right.injection_id.as_str(),
            ))
    });

    let mut seen_keys: HashSet<(&str, &str)> = HashSet::new();
    let mut system_parts = Vec::new();
    let mut developer_parts = Vec::new();

    for receipt in ordered {
        if embedded_injection_ids.contains(receipt.injection_id.as_str()) {
            continue;
        }
        let dedup_key = (
            receipt.injection_id.as_str(),
            receipt.rendered_content_digest.as_hex(),
        );
        if !seen_keys.insert(dedup_key) {
            continue;
        }
        let Some(text) = resolver.resolve_contribution(receipt) else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        match receipt.placement {
            PromptRegion::SystemInstructions => system_parts.push(text),
            _ => developer_parts.push(text),
        }
    }

    (system_parts, developer_parts)
}

fn build_combined_instructions(
    override_str: Option<&str>,
    system_contributions: &[String],
) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(instructions) = override_str
        .map(str::trim)
        .filter(|instructions| !instructions.is_empty())
    {
        parts.push(instructions);
    }
    for contrib in system_contributions {
        let trimmed = contrib.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed);
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn extract_host_call_order(msg: &CanonicalMessage) -> Vec<(LogicalCallId, Option<ProviderCallId>)> {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                Some((spec.logical_call_id, spec.provider_call_id.clone()))
            }
            _ => None,
        })
        .collect()
}

fn encode_chat_message_slice(
    messages: &[CanonicalMessage],
    compat: &ChatCompletionsCompat,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenAiError> {
    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)> = Vec::new();
    let mut idx = 0;

    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                #[expect(
                    clippy::unreachable,
                    reason = "the enclosing match arm admits only the three roles listed here"
                )]
                let role_str = match msg.role {
                    MessageRole::System => "system",
                    MessageRole::Developer => {
                        if compat.supports_developer_role {
                            "developer"
                        } else {
                            "system"
                        }
                    }
                    MessageRole::User => "user",
                    _ => unreachable!(),
                };

                let mut text_segments: Vec<String> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            text_segments.push(text.clone());
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_segments
                                .push(format!("[artifact: {display_label} ({media_type})]"));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                    }
                }

                if !text_segments.is_empty() || inline_tool_results.is_empty() {
                    out_messages.push(json!({
                        "role": role_str,
                        "content": text_segments.join("\n"),
                    }));
                }

                if !inline_tool_results.is_empty() {
                    emit_ordered_chat_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        out_messages,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut text_segments: Vec<String> = Vec::new();
                let mut reasoning_segments: Vec<String> = Vec::new();
                let mut function_calls: Vec<&ToolCallSpec> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            let cleaned = if compat.strip_thinking_history {
                                strip_leading_think_tags(text)
                            } else {
                                text.clone()
                            };
                            if !cleaned.is_empty() {
                                text_segments.push(cleaned);
                            }
                        }
                        ContentBlock::Reasoning { text, signature } => {
                            // Never downgrade encrypted/signed payloads to plain text.
                            // When strip_thinking_history is false, preserve unsigned plaintext
                            // reasoning under `reasoning_content`.
                            if !compat.strip_thinking_history
                                && signature.is_none()
                                && !text.is_empty()
                            {
                                reasoning_segments.push(text.clone());
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                function_calls.push(spec);
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            text_segments.push(format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            text_segments
                                .push(format!("[artifact: {display_label} ({media_type})]"));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                    }
                }

                let mut encoded_tool_calls: Vec<Value> = Vec::with_capacity(function_calls.len());
                for spec in function_calls {
                    let native_call_id = spec
                        .provider_call_id
                        .as_ref()
                        .map(|id| id.as_str().trim())
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| OpenAiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                                spec.tool_name, spec.logical_call_id
                            ),
                        })?;

                    let arguments_str = serde_json::to_string(&spec.arguments_json)
                        .map_err(|error| OpenAiError::Json(error.to_string()))?;

                    encoded_tool_calls.push(json!({
                        "id": native_call_id,
                        "type": "function",
                        "function": {
                            "name": spec.tool_name,
                            "arguments": arguments_str,
                        }
                    }));
                }

                let joined_text = text_segments.join("\n");
                if !joined_text.is_empty()
                    || !encoded_tool_calls.is_empty()
                    || !reasoning_segments.is_empty()
                {
                    let mut asst_obj = Map::new();
                    asst_obj.insert("role".to_owned(), Value::String("assistant".to_owned()));
                    if joined_text.is_empty() && !encoded_tool_calls.is_empty() {
                        asst_obj.insert("content".to_owned(), Value::Null);
                    } else {
                        asst_obj.insert("content".to_owned(), Value::String(joined_text));
                    }
                    if !reasoning_segments.is_empty() {
                        asst_obj.insert(
                            "reasoning_content".to_owned(),
                            Value::String(reasoning_segments.join("\n")),
                        );
                    }
                    if !encoded_tool_calls.is_empty() {
                        asst_obj.insert("tool_calls".to_owned(), Value::Array(encoded_tool_calls));
                    }
                    out_messages.push(Value::Object(asst_obj));
                }

                idx += 1;
            }

            MessageRole::Tool => {
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_msg) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_msg.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_chat_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    out_messages,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn emit_ordered_chat_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenAiError> {
    let mut resolved: Vec<(usize, &ToolResultBlock, String)> = Vec::with_capacity(results.len());
    for (orig_idx, result) in results.iter().enumerate() {
        let native_id = result
            .provider_call_id
            .as_ref()
            .or_else(|| call_id_by_logical.get(&result.logical_call_id))
            .map(|id| id.as_str().trim().to_owned())
            .filter(|value| !value.is_empty())
            .ok_or_else(|| OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "cannot encode tool message for `{}` ({}) without native ProviderCallId",
                    result.tool_name, result.logical_call_id
                ),
            })?;
        resolved.push((orig_idx, result, native_id));
    }

    resolved.sort_by_key(|(orig_idx, result, native_id)| {
        let canonical_pos = expected_call_order
            .iter()
            .position(|(expected_logical, expected_native)| {
                *expected_logical == result.logical_call_id
                    || expected_native
                        .as_ref()
                        .is_some_and(|n| n.as_str() == native_id.as_str())
            })
            .unwrap_or(usize::MAX);
        (canonical_pos, *orig_idx)
    });

    let mut emitted_call_ids: HashSet<String> = HashSet::new();
    for (_orig_idx, result, native_id) in resolved {
        if !emitted_call_ids.insert(native_id.clone()) {
            continue;
        }
        let output_str = encode_tool_outcome(&result.outcome);
        out_messages.push(json!({
            "role": "tool",
            "tool_call_id": native_id,
            "content": output_str,
        }));
    }

    Ok(())
}

// ============================================================================
// SSE (`stream: true`) & Non-Streaming JSON Response Parser
// ============================================================================

/// Durable payload hashed to derive [`ReplayAttachment::payload_ref`] for Chat Completions turns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatCompletionsReplayPayload {
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub has_thinking: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_digest: Option<ContentDigest>,
    pub correlations: Vec<OpenAiCallCorrelation>,
}

#[derive(Debug, Clone)]
struct PendingChatToolCall {
    logical_call_id: LogicalCallId,
    raw_call_id: Option<String>,
    tool_name: String,
    arguments_buf: String,
}

#[derive(Debug, Default)]
struct ChatStreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    finish_reason_raw: Option<String>,
    usage: Option<TokenUsage>,
    reasoning_buf: String,
    text_buf: String,
    think_splitter: ThinkTagStreamSplitter,
    tool_calls: BTreeMap<usize, PendingChatToolCall>,
    refusal_buf: String,
    had_refusal: bool,
    seen_any_frame: bool,
}

/// Parse an `OpenAI` Chat Completions SSE (`text/event-stream`) byte payload, separating
/// `reasoning_content`/`reasoning` and `<think>...</think>` tags from user-visible `TextDelta`s,
/// reassembling streamed `delta.tool_calls` by `index`, and enforcing RFC-0001 B4 correlation.
pub async fn parse_chat_completions_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_chat_completions_stream_with_callback(sse_bytes, ctx, id_alloc, event_tx, None).await
}

/// Parse an `OpenAI` Chat Completions SSE stream with an optional live [`ThinkingCallback`].
pub async fn parse_chat_completions_stream_with_callback(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<ProviderTurnResult, OpenAiError> {
    if sse_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "Chat Completions SSE body length {} exceeds maximum allowed {} bytes",
            sse_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }

    let text = std::str::from_utf8(sse_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!("SSE body is not valid UTF-8: {error}"))
    })?;

    let mut acc = ChatStreamAccumulator::default();
    let mut current_data_lines: Vec<&str> = Vec::new();
    let mut current_frame_bytes: usize = 0;

    for line in text.lines().flat_map(|segment| segment.split('\r')) {
        if line.len() > MAX_SSE_LINE_BYTES {
            return Err(OpenAiError::MalformedResponse(format!(
                "Chat Completions SSE line length {} exceeds maximum allowed {} bytes",
                line.len(),
                MAX_SSE_LINE_BYTES
            )));
        }
        if line.is_empty() {
            if !current_data_lines.is_empty() {
                current_frame_bytes = 0;
                let done = process_chat_sse_frame(
                    &current_data_lines,
                    &mut acc,
                    ctx,
                    id_alloc,
                    event_tx,
                    thinking_cb,
                )
                .await?;
                current_data_lines.clear();
                if done {
                    break;
                }
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.strip_prefix(' ').unwrap_or(rest);
            let added = data
                .len()
                .saturating_add(usize::from(!current_data_lines.is_empty()));
            current_frame_bytes = current_frame_bytes.saturating_add(added);
            if current_frame_bytes > MAX_SSE_LINE_BYTES {
                return Err(OpenAiError::MalformedResponse(format!(
                    "Chat Completions SSE frame data length {current_frame_bytes} exceeds maximum allowed {MAX_SSE_LINE_BYTES} bytes"
                )));
            }
            current_data_lines.push(data);
        }
    }

    if !current_data_lines.is_empty() {
        let _ = process_chat_sse_frame(
            &current_data_lines,
            &mut acc,
            ctx,
            id_alloc,
            event_tx,
            thinking_cb,
        )
        .await?;
    }

    if !acc.seen_any_frame {
        return Err(OpenAiError::MalformedResponse(
            "Chat Completions SSE stream contained zero data frames".to_owned(),
        ));
    }

    finalize_chat_turn(acc, ctx, event_tx, thinking_cb).await
}

async fn process_chat_sse_frame(
    data_lines: &[&str],
    acc: &mut ChatStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, OpenAiError> {
    if data_lines.is_empty() {
        return Ok(false);
    }
    let raw_data: Cow<'_, str> = if let [line] = data_lines {
        Cow::Borrowed(line)
    } else {
        Cow::Owned(data_lines.join("\n"))
    };
    let trimmed = raw_data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.seen_any_frame = true;
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid Chat SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    if payload.get("error").is_some_and(|value| !value.is_null()) {
        let (code, message) = extract_chat_error_fields(payload.get("error"), "Chat SSE error");
        return Err(OpenAiError::ProviderResponseFailed { code, message });
    }

    if acc.response_id.is_none() {
        if let Some(id) = payload
            .get("id")
            .and_then(Value::as_str)
            .filter(|value| !value.trim().is_empty())
        {
            acc.response_id = Some(id.to_owned());
        }
    }
    ensure_chat_acknowledged(acc, ctx, event_tx).await?;

    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }

            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                ingest_chat_delta_or_message(acc, delta, id_alloc, event_tx, thinking_cb).await?;
            }
        }
    }

    Ok(false)
}

/// Parse a non-streaming `OpenAI` Chat Completions JSON response (`application/json`).
pub async fn parse_chat_completions_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_chat_completions_body_with_callback(json_bytes, ctx, id_alloc, event_tx, None).await
}

/// Parse a non-streaming `OpenAI` Chat Completions JSON response with an optional [`ThinkingCallback`].
pub async fn parse_chat_completions_body_with_callback(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<ProviderTurnResult, OpenAiError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "Chat Completions JSON response body length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!(
            "invalid Chat Completions JSON response body: {error}"
        ))
    })?;

    if !payload.is_object() {
        return Err(OpenAiError::MalformedResponse(
            "expected top-level JSON object for Chat Completions body".to_owned(),
        ));
    }

    if payload.get("error").is_some_and(|value| !value.is_null())
        && payload.get("choices").is_none()
    {
        let (code, message) =
            extract_chat_error_fields(payload.get("error"), "Chat Completions API error");
        return Err(OpenAiError::ProviderResponseFailed { code, message });
    }

    let mut acc = ChatStreamAccumulator {
        seen_any_frame: true,
        ..ChatStreamAccumulator::default()
    };

    if let Some(id) = payload
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
    {
        acc.response_id = Some(id.to_owned());
    }
    ensure_chat_acknowledged(&mut acc, ctx, event_tx).await?;

    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }
            if let Some(msg) = choice.get("message").or_else(|| choice.get("delta")) {
                ingest_chat_delta_or_message(&mut acc, msg, id_alloc, event_tx, thinking_cb)
                    .await?;
            }
        }
    }

    finalize_chat_turn(acc, ctx, event_tx, thinking_cb).await
}

async fn ingest_chat_delta_or_message(
    acc: &mut ChatStreamAccumulator,
    obj: &Value,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenAiError> {
    if let Some(refusal) = obj.get("refusal").and_then(Value::as_str) {
        if !refusal.is_empty() {
            acc.refusal_buf.push_str(refusal);
            acc.had_refusal = true;
        }
    }

    // 1. Explicit `reasoning_content` or `reasoning` field (vLLM, DeepSeek, OpenRouter, SGLang).
    let explicit_reasoning = obj
        .get("reasoning_content")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .or_else(|| {
            obj.get("reasoning")
                .and_then(Value::as_str)
                .filter(|value| !value.is_empty())
        });

    if let Some(r_delta) = explicit_reasoning {
        emit_thinking_delta(acc, r_delta, event_tx, thinking_cb).await?;
    }

    // 2. `content` string or structured content parts routed through `ThinkTagStreamSplitter`.
    if let Some(content_str) = obj.get("content").and_then(Value::as_str) {
        if !content_str.is_empty() {
            let split = acc.think_splitter.push(content_str);
            if !split.thinking_delta.is_empty() {
                emit_thinking_delta(acc, &split.thinking_delta, event_tx, thinking_cb).await?;
            }
            if !split.text_delta.is_empty() {
                acc.text_buf.push_str(&split.text_delta);
                send_chat_event(
                    event_tx,
                    ProviderEvent::TextDelta {
                        delta: split.text_delta,
                    },
                )
                .await?;
            }
        }
    } else if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            let part_type = part.get("type").and_then(Value::as_str).unwrap_or("text");
            match part_type {
                "thinking" | "reasoning" => {
                    if let Some(text) = part
                        .get("thinking")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                    {
                        emit_thinking_delta(acc, text, event_tx, thinking_cb).await?;
                    }
                }
                "refusal" => {
                    if let Some(refusal) = part
                        .get("refusal")
                        .or_else(|| part.get("text"))
                        .and_then(Value::as_str)
                        .filter(|value| !value.is_empty())
                    {
                        acc.refusal_buf.push_str(refusal);
                        acc.had_refusal = true;
                    }
                }
                _ => {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            let split = acc.think_splitter.push(text);
                            if !split.thinking_delta.is_empty() {
                                emit_thinking_delta(
                                    acc,
                                    &split.thinking_delta,
                                    event_tx,
                                    thinking_cb,
                                )
                                .await?;
                            }
                            if !split.text_delta.is_empty() {
                                acc.text_buf.push_str(&split.text_delta);
                                send_chat_event(
                                    event_tx,
                                    ProviderEvent::TextDelta {
                                        delta: split.text_delta,
                                    },
                                )
                                .await?;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Streamed or complete `tool_calls` reassembled by `index`.
    if let Some(tc_arr) = obj.get("tool_calls").and_then(Value::as_array) {
        for (arr_pos, tc_item) in tc_arr.iter().enumerate() {
            let index = tc_item
                .get("index")
                .and_then(Value::as_u64)
                .map(wire_index)
                .transpose()?
                .unwrap_or(arr_pos);
            let raw_id = tc_item
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let fn_obj = tc_item.get("function");
            let fn_name = fn_obj
                .and_then(|function| function.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let fn_args_delta = fn_obj
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("");

            let logical_id = if let Some(existing) = acc.tool_calls.get_mut(&index) {
                let existing_id = existing
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                let incoming_id = raw_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                match (existing_id, incoming_id) {
                    (Some(ex), Some(inc)) if ex != inc => {
                        return Err(OpenAiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::ConflictingCallId,
                            logical_call_ids: vec![existing.logical_call_id],
                            native_call_id: Some(inc.to_owned()),
                            detail: format!(
                                "streamed tool_calls[{index}] ({}) supplied conflicting native id `{inc}` (previously `{ex}`); batch rejected before execution",
                                existing.logical_call_id
                            ),
                        });
                    }
                    (None, Some(inc)) => {
                        existing.raw_call_id = Some(inc.to_owned());
                    }
                    _ => {}
                }
                if !fn_name.is_empty() {
                    if existing.tool_name.is_empty() {
                        fn_name.clone_into(&mut existing.tool_name);
                    } else {
                        // Preserve clean streamed name accumulation (including repeated
                        // single-character or token deltas like `"a"` + `"a"` -> `"aa"`),
                        // while only skipping an exact repeat of the full name when the
                        // server re-sent the matching call `id` or arguments have already
                        // started streaming for a multi-char function name.
                        let is_redundant_full_name_repeat = existing.tool_name == fn_name
                            && (incoming_id.is_some()
                                || (fn_name.len() > 1
                                    && (!existing.arguments_buf.is_empty()
                                        || !fn_args_delta.is_empty())));
                        if !is_redundant_full_name_repeat {
                            existing.tool_name.push_str(fn_name);
                        }
                    }
                }
                existing.arguments_buf.push_str(fn_args_delta);
                existing.logical_call_id
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.tool_calls.insert(
                    index,
                    PendingChatToolCall {
                        logical_call_id,
                        raw_call_id: raw_id,
                        tool_name: fn_name.to_owned(),
                        arguments_buf: fn_args_delta.to_owned(),
                    },
                );
                logical_call_id
            };

            if !fn_args_delta.is_empty() {
                send_chat_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id: logical_id,
                        delta_json: fn_args_delta.to_owned(),
                    },
                )
                .await?;
            }
        }
    }

    Ok(())
}

async fn emit_thinking_delta(
    acc: &mut ChatStreamAccumulator,
    delta: &str,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenAiError> {
    if delta.is_empty() {
        return Ok(());
    }
    acc.reasoning_buf.push_str(delta);
    if let Some(cb) = thinking_cb {
        cb(delta);
    }
    send_chat_event(
        event_tx,
        ProviderEvent::ReasoningDelta {
            delta: delta.to_owned(),
        },
    )
    .await
}

async fn finalize_chat_turn(
    mut acc: ChatStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<ProviderTurnResult, OpenAiError> {
    // Flush any trailing bytes held in `<think>` tag lookahead buffer.
    let flushed = acc.think_splitter.finish();
    if !flushed.thinking_delta.is_empty() {
        emit_thinking_delta(&mut acc, &flushed.thinking_delta, event_tx, thinking_cb).await?;
    }
    if !flushed.text_delta.is_empty() {
        acc.text_buf.push_str(&flushed.text_delta);
        send_chat_event(
            event_tx,
            ProviderEvent::TextDelta {
                delta: flushed.text_delta,
            },
        )
        .await?;
    }

    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

    // ------------------------------------------------------------------------
    // Refusal & `content_filter` Isolation (H12):
    // Mirror `oms-provider-anthropic` and `oms-provider-google`: whenever a
    // turn ended in refusal or `content_filter`, suppress/clear all tool calls
    // (NEVER emit `ToolCallProposed` or return `ProviderFinishReason::ToolCalls`),
    // isolate blocked content from canonical replay, emit `RefusalDiagnostic`,
    // and prioritize `ContentFilter` / `Refusal` ahead of `ToolCalls`.
    // ------------------------------------------------------------------------
    let is_content_filter = acc.finish_reason_raw.as_deref() == Some("content_filter");
    let is_refusal = acc.had_refusal || acc.finish_reason_raw.as_deref() == Some("refusal");

    if is_content_filter || is_refusal {
        let buffered = std::mem::take(&mut acc.refusal_buf);
        let (provider_code, message) = if is_content_filter {
            let msg = if buffered.trim().is_empty() {
                "OpenAI Chat Completions turn isolated due to content_filter".to_owned()
            } else {
                buffered
            };
            (Some("content_filter".to_owned()), msg)
        } else {
            let msg = if buffered.trim().is_empty() {
                "OpenAI Chat Completions turn ended with refusal".to_owned()
            } else {
                buffered
            };
            (Some("refusal".to_owned()), msg)
        };
        send_chat_event(
            event_tx,
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            },
        )
        .await?;

        if has_usage {
            send_chat_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let finish_reason = if is_content_filter {
            ProviderFinishReason::ContentFilter
        } else {
            ProviderFinishReason::Refusal
        };

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        send_chat_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    // Enforce RFC-0001 B4 correlation invariants across the ENTIRE tool call batch
    // BEFORE emitting ANY `ToolCallProposed` or `Completed` events!
    validate_chat_tool_call_batch(&acc.tool_calls)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    if !acc.reasoning_buf.is_empty() {
        assistant_content.push(ContentBlock::Reasoning {
            text: acc.reasoning_buf.clone(),
            signature: None,
        });
    }
    if !acc.text_buf.is_empty() {
        assistant_content.push(ContentBlock::Text {
            text: acc.text_buf.clone(),
        });
    }

    let mut tool_calls: Vec<ToolCallSpec> = Vec::with_capacity(acc.tool_calls.len());
    for (_idx, pending) in acc.tool_calls {
        let native_id_str = pending
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .ok_or_else(|| OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "chat tool_call `{}` ({}) missing native id",
                    pending.tool_name, pending.logical_call_id
                ),
            })?;
        let provider_call_id = ProviderCallId::new(native_id_str).map_err(|error| {
            OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(native_id_str.to_owned()),
                detail: format!("invalid native tool_call id: {error}"),
            }
        })?;

        if pending.tool_name.trim().is_empty() {
            return Err(OpenAiError::MalformedResponse(format!(
                "chat tool_call ({}) missing function.name",
                pending.logical_call_id
            )));
        }

        let raw_args = pending.arguments_buf.trim();
        let arguments_json: Value = if raw_args.is_empty() {
            json!({})
        } else {
            serde_json::from_str(raw_args).map_err(|error| {
                OpenAiError::MalformedResponse(format!(
                    "invalid JSON arguments for tool `{}` ({}): {error}",
                    pending.tool_name, pending.logical_call_id
                ))
            })?
        };

        let spec = ToolCallSpec {
            logical_call_id: pending.logical_call_id,
            provider_call_id: Some(provider_call_id),
            provider_item_id: None,
            execution_owner: ExecutionOwner::Host,
            tool_name: pending.tool_name,
            arguments_json,
        };
        assistant_content.push(ContentBlock::ToolCall(spec.clone()));
        tool_calls.push(spec);
    }

    for spec in &tool_calls {
        send_chat_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_chat_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let replay_attachments = build_chat_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &acc.reasoning_buf,
        &tool_calls,
    )?;
    for att in &replay_attachments {
        send_chat_event(
            event_tx,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
    }

    let finish_reason = determine_chat_finish_reason(
        !tool_calls.is_empty(),
        acc.finish_reason_raw.as_deref(),
        acc.had_refusal,
        assistant_content.is_empty(),
    );

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation: None,
    };

    send_chat_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

fn validate_chat_tool_call_batch(
    tool_calls: &BTreeMap<usize, PendingChatToolCall>,
) -> Result<(), OpenAiError> {
    let mut call_ids_order: Vec<String> = Vec::new();
    let mut logical_ids_by_native: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for pending in tool_calls.values() {
        let trimmed_opt = pending
            .raw_call_id
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());

        let Some(native_id) = trimmed_opt else {
            return Err(OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: None,
                detail: format!(
                    "host-owned tool_call `{}` assigned {} has missing or empty native id; batch rejected before execution",
                    pending.tool_name, pending.logical_call_id
                ),
            });
        };

        if let Err(err) = ProviderCallId::new(native_id) {
            return Err(OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(native_id.to_owned()),
                detail: format!(
                    "host-owned tool_call `{}` assigned {} has invalid native id: {err}",
                    pending.tool_name, pending.logical_call_id
                ),
            });
        }

        let entry = logical_ids_by_native
            .entry(native_id.to_owned())
            .or_insert_with(|| {
                call_ids_order.push(native_id.to_owned());
                Vec::new()
            });
        entry.push(pending.logical_call_id);
    }

    for native_id in call_ids_order {
        if let Some(logical_ids) = logical_ids_by_native.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(OpenAiError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateCallId,
                    logical_call_ids: logical_ids.clone(),
                    native_call_id: Some(native_id.clone()),
                    detail: format!(
                        "duplicate native tool_call id `{native_id}` across {} host-owned tool calls ({:?}); batch rejected before execution",
                        logical_ids.len(),
                        logical_ids
                    ),
                });
            }
        }
    }

    Ok(())
}

fn build_chat_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    reasoning_text: &str,
    tool_calls: &[ToolCallSpec],
) -> Result<Vec<ReplayAttachment>, OpenAiError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let correlations: Vec<OpenAiCallCorrelation> = tool_calls
        .iter()
        .map(|tc| OpenAiCallCorrelation {
            logical_call_id: tc.logical_call_id,
            provider_call_id: tc.provider_call_id.clone(),
            provider_item_id: tc.provider_item_id.clone(),
            execution_owner: tc.execution_owner,
            tool_name: tc.tool_name.clone(),
        })
        .collect();

    let has_thinking = !reasoning_text.is_empty();
    let thinking_digest = if has_thinking {
        Some(ContentDigest::sha256_of(reasoning_text.as_bytes()))
    } else {
        None
    };

    let mut attachments = Vec::new();
    if !correlations.is_empty() || has_thinking || response_id.is_some() {
        let corr_payload = ChatCompletionsReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            has_thinking,
            thinking_digest,
            correlations,
        };
        let bytes = serde_json::to_vec(&corr_payload)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        let digest = ContentDigest::sha256_of(&bytes);
        let payload_ref = BlobRef::new(format!("blob:sha256:{}", digest.as_hex()))?;

        let scope = if has_thinking {
            format!(
                "turn:{}:thinking_and_correlation_metadata",
                ctx.turn_id.as_u64()
            )
        } else {
            format!("turn:{}:correlation_metadata", ctx.turn_id.as_u64())
        };

        attachments.push(ReplayAttachment {
            owner,
            format_version,
            scope,
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::CorrelationMetadata,
        });
    }

    Ok(attachments)
}

fn determine_chat_finish_reason(
    has_tool_calls: bool,
    raw_finish_reason: Option<&str>,
    had_refusal: bool,
    _assistant_content_empty: bool,
) -> ProviderFinishReason {
    if raw_finish_reason == Some("content_filter") {
        return ProviderFinishReason::ContentFilter;
    }
    if had_refusal || raw_finish_reason == Some("refusal") {
        return ProviderFinishReason::Refusal;
    }
    if has_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    if let Some(fr) = raw_finish_reason {
        match fr {
            "tool_calls" | "function_call" => return ProviderFinishReason::ToolCalls,
            "length" | "max_tokens" => return ProviderFinishReason::Length,
            "cancelled" => return ProviderFinishReason::Cancelled,
            "error" => return ProviderFinishReason::Error,
            _ => {}
        }
    }
    ProviderFinishReason::Stop
}

fn parse_chat_token_usage(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let prompt_opt = val
        .get("prompt_tokens")
        .or_else(|| val.get("input_tokens"))
        .and_then(Value::as_u64);
    let completion_opt = val
        .get("completion_tokens")
        .or_else(|| val.get("output_tokens"))
        .and_then(Value::as_u64);
    let total_opt = val.get("total_tokens").and_then(Value::as_u64);

    if prompt_opt.is_none() && completion_opt.is_none() && total_opt.is_none() {
        return None;
    }

    let input_tokens = prompt_opt.unwrap_or(0);
    let output_tokens =
        completion_opt.unwrap_or_else(|| total_opt.unwrap_or(0).saturating_sub(input_tokens));
    let cached_input_tokens = val
        .pointer("/prompt_tokens_details/cached_tokens")
        .or_else(|| val.pointer("/input_tokens_details/cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = val
        .pointer("/completion_tokens_details/reasoning_tokens")
        .or_else(|| val.pointer("/output_tokens_details/reasoning_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);

    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    })
}

fn extract_chat_error_fields(
    err_val: Option<&Value>,
    default_msg: &str,
) -> (Option<String>, String) {
    let Some(val) = err_val else {
        return (None, default_msg.to_owned());
    };
    if let Some(text) = val.as_str() {
        return (None, scrub_credentials(text));
    }
    let code = val.get("code").and_then(|raw_code| {
        raw_code
            .as_str()
            .map(scrub_credentials)
            .or_else(|| raw_code.as_i64().map(|n| n.to_string()))
    });
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map_or_else(|| default_msg.to_owned(), scrub_credentials);
    (code, message)
}

async fn ensure_chat_acknowledged(
    acc: &mut ChatStreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), OpenAiError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_chat_event(
            event_tx,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

async fn send_chat_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), OpenAiError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| OpenAiError::StreamReceiverClosed)
}

// ============================================================================
// `OpenAiChatCompletionsProvider` & Unified `AnyOpenAiProvider`
// ============================================================================

/// `OpenAI` Chat Completions (`/v1/chat/completions`, `api: openai-completions`) provider
/// implementing [`oms_sdk::Provider`] (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or bearer tokens.
/// - Delegates `Authorization: Bearer <secret>` injection exclusively to the host broker
///   with explicit [`RedirectPolicy`] enforcement (default `DenyAll`).
pub struct OpenAiChatCompletionsProvider {
    config: OpenAiChatCompletionsConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    thinking_callback: Option<ThinkingCallback>,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

impl OpenAiChatCompletionsProvider {
    /// Construct a validated [`OpenAiChatCompletionsProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: OpenAiChatCompletionsConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, OpenAiError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            thinking_callback: None,
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Attach an optional live [`ThinkingCallback`] invoked on every extracted thinking delta
    /// (both `reasoning_content`/`reasoning` and split `<think>...</think>` blocks).
    pub fn with_thinking_callback(mut self, callback: ThinkingCallback) -> Self {
        self.thinking_callback = Some(callback);
        self
    }

    /// Override the initial [`ConnectionEpoch`].
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID.
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &OpenAiChatCompletionsConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded `/v1/chat/completions` request.
    ///
    /// Strictly passes [`OpenAiChatCompletionsConfig::secret_handle`] to the host broker and
    /// NEVER embeds raw credentials in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedChatCompletionsRequest,
        plan: &ProviderRequestPlan,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        let body_bytes = serde_json::to_vec(&encoded.body)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;

        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            if self.config.stream {
                "text/event-stream, application/json".to_owned()
            } else {
                "application/json".to_owned()
            },
        );
        if let Some(ref routing_key) = plan.cache_routing_key {
            headers.insert(
                "x-oms-prompt-cache-key".to_owned(),
                routing_key.as_str().to_owned(),
            );
        }

        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers,
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let messages = &plan.messages;
        let mut atomic_exchange_groups: Vec<Vec<u64>> = Vec::new();
        let mut entry_to_group_idx: HashMap<u64, usize> = HashMap::new();
        let mut call_logical_to_group: HashMap<LogicalCallId, usize> = HashMap::new();
        let mut call_native_to_group: HashMap<String, usize> = HashMap::new();

        for msg in messages {
            if msg.role == MessageRole::Assistant {
                let host_calls: Vec<_> = msg
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::ToolCall(spec)
                            if spec.execution_owner == ExecutionOwner::Host =>
                        {
                            Some(spec)
                        }
                        _ => None,
                    })
                    .collect();

                if !host_calls.is_empty() {
                    let group_idx = atomic_exchange_groups.len();
                    atomic_exchange_groups.push(vec![msg.entry_id]);
                    entry_to_group_idx.insert(msg.entry_id, group_idx);
                    for spec in host_calls {
                        call_logical_to_group.insert(spec.logical_call_id, group_idx);
                        if let Some(ref native_id) = spec.provider_call_id {
                            call_native_to_group.insert(native_id.as_str().to_owned(), group_idx);
                        }
                    }
                }
            } else {
                let mut matched_groups: BTreeSet<usize> = BTreeSet::new();
                for block in &msg.content {
                    if let ContentBlock::ToolResult(res) = block {
                        if let Some(&g_idx) = call_logical_to_group.get(&res.logical_call_id) {
                            matched_groups.insert(g_idx);
                        } else if let Some(ref native_id) = res.provider_call_id {
                            if let Some(&g_idx) = call_native_to_group.get(native_id.as_str()) {
                                matched_groups.insert(g_idx);
                            }
                        }
                    }
                }
                for g_idx in matched_groups {
                    if let Some(group) = atomic_exchange_groups.get_mut(g_idx) {
                        if !group.contains(&msg.entry_id) {
                            group.push(msg.entry_id);
                        }
                        entry_to_group_idx.insert(msg.entry_id, g_idx);
                    }
                }
            }
        }

        let mut protected_spans: Vec<SpanRange> = Vec::new();
        let mut protected_indices: HashSet<usize> = HashSet::new();

        let mut leading_sys_end: Option<usize> = None;
        for (idx, msg) in messages.iter().enumerate() {
            if matches!(msg.role, MessageRole::System | MessageRole::Developer) {
                leading_sys_end = Some(idx);
                protected_indices.insert(idx);
            } else {
                break;
            }
        }
        if let Some((first_msg, end_msg)) =
            leading_sys_end.and_then(|end_idx| messages.first().zip(messages.get(end_idx)))
        {
            protected_spans.push(SpanRange {
                start_entry: first_msg.entry_id,
                end_entry: end_msg.entry_id,
            });
        }

        let entry_to_index: HashMap<u64, usize> = messages
            .iter()
            .enumerate()
            .map(|(i, message)| (message.entry_id, i))
            .collect();

        if let Some(last_msg) = messages.last() {
            if let Some(&g_idx) = entry_to_group_idx.get(&last_msg.entry_id) {
                if let Some(group) = atomic_exchange_groups.get(g_idx) {
                    if let (Some(&first), Some(&last)) = (group.first(), group.last()) {
                        let span = SpanRange {
                            start_entry: first,
                            end_entry: last,
                        };
                        if !protected_spans.contains(&span) {
                            protected_spans.push(span);
                        }
                        for entry_id in group {
                            if let Some(&idx) = entry_to_index.get(entry_id) {
                                protected_indices.insert(idx);
                            }
                        }
                    }
                }
            } else {
                let last_idx = messages.len() - 1;
                if !protected_indices.contains(&last_idx) {
                    protected_indices.insert(last_idx);
                    protected_spans.push(SpanRange {
                        start_entry: last_msg.entry_id,
                        end_entry: last_msg.entry_id,
                    });
                }
            }
        }

        let mut warm_boundaries: BTreeSet<u32> = BTreeSet::new();
        let mut cacheable_positions: BTreeSet<u32> = BTreeSet::new();

        if let Some(end_idx) = leading_sys_end {
            let pos = u32::try_from(end_idx).unwrap_or(u32::MAX);
            warm_boundaries.insert(pos);
            cacheable_positions.insert(pos);
        }
        for group in &atomic_exchange_groups {
            if let Some(last_entry_id) = group.last() {
                if let Some(&idx) = entry_to_index.get(last_entry_id) {
                    let pos = u32::try_from(idx).unwrap_or(u32::MAX);
                    warm_boundaries.insert(pos);
                    cacheable_positions.insert(pos);
                }
            }
        }
        for (idx, msg) in messages.iter().enumerate() {
            if msg.role == MessageRole::Assistant && !entry_to_group_idx.contains_key(&msg.entry_id)
            {
                let pos = u32::try_from(idx).unwrap_or(u32::MAX);
                warm_boundaries.insert(pos);
                cacheable_positions.insert(pos);
            }
        }

        let mut permitted_rewrite_regions: Vec<SpanRange> = Vec::new();
        let mut region_start: Option<u64> = None;
        let mut region_end: Option<u64> = None;
        for (idx, msg) in messages.iter().enumerate() {
            if protected_indices.contains(&idx) {
                if let (Some(start_entry), Some(end_entry)) =
                    (region_start.take(), region_end.take())
                {
                    permitted_rewrite_regions.push(SpanRange {
                        start_entry,
                        end_entry,
                    });
                }
            } else {
                if region_start.is_none() {
                    region_start = Some(msg.entry_id);
                }
                region_end = Some(msg.entry_id);
            }
        }
        if let (Some(start_entry), Some(end_entry)) = (region_start, region_end) {
            permitted_rewrite_regions.push(SpanRange {
                start_entry,
                end_entry,
            });
        }

        let estimated_input_cost = estimate_chat_plan_token_cost(&self.config, plan);

        ProjectionConstraints {
            protected_spans,
            atomic_exchange_groups,
            cacheable_block_positions: cacheable_positions.into_iter().collect(),
            warm_prefix_boundaries: warm_boundaries.into_iter().collect(),
            permitted_rewrite_regions,
            native_replay_requirements: vec![
                "preserve_atomic_tool_call_result_pairs".to_owned(),
                "require_unique_non_empty_native_call_ids".to_owned(),
                "strip_thinking_history_when_configured".to_owned(),
            ],
            estimated_input_cost,
        }
    }

    /// Execute a streaming `/v1/chat/completions` turn returning the strongly typed [`OpenAiError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        let now_unix_ms = self.clock.now_unix_ms();
        let conn_epoch = self.connection_epoch();

        let mut encode_opts = EncodeOptions::new(now_unix_ms).with_connection_epoch(conn_epoch);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }

        let encoded =
            encode_chat_completions_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded, &plan)?;

        let http_resp = self
            .http_broker
            .execute_http(http_req)
            .await
            .map_err(OpenAiError::Broker)?;

        if !(200..300).contains(&http_resp.status) {
            let (provider_code, body_excerpt) = parse_chat_http_error_excerpt(&http_resp.body);
            return Err(OpenAiError::HttpStatus {
                status: http_resp.status,
                provider_code,
                body_excerpt,
            });
        }

        let parse_ctx = ParseContext {
            connection_epoch: conn_epoch,
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: None,
        };

        if is_sse_response(&http_resp.headers, &http_resp.body) {
            parse_chat_completions_stream_with_callback(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
                self.thinking_callback.as_ref(),
            )
            .await
        } else {
            parse_chat_completions_body_with_callback(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
                self.thinking_callback.as_ref(),
            )
            .await
        }
    }
}

#[async_trait]
impl Provider for OpenAiChatCompletionsProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_MODULE_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

/// Unified polymorphic `OpenAI` provider enum driving either `/v1/responses`
/// ([`OpenAiResponsesProvider`]) or `/v1/chat/completions`
/// ([`OpenAiChatCompletionsProvider`]) seamlessly through `Arc<dyn oms_sdk::Provider>`.
pub enum AnyOpenAiProvider {
    Responses(OpenAiResponsesProvider),
    ChatCompletions(OpenAiChatCompletionsProvider),
}

impl AnyOpenAiProvider {
    pub const fn api_kind(&self) -> OpenAiApiKind {
        match self {
            Self::Responses(_) => OpenAiApiKind::Responses,
            Self::ChatCompletions(_) => OpenAiApiKind::ChatCompletions,
        }
    }

    pub fn endpoint_url(&self) -> &str {
        match self {
            Self::Responses(provider) => &provider.config().endpoint_url,
            Self::ChatCompletions(provider) => &provider.config().endpoint_url,
        }
    }

    pub fn model(&self) -> &str {
        match self {
            Self::Responses(provider) => &provider.config().model,
            Self::ChatCompletions(provider) => &provider.config().model,
        }
    }

    /// Wrap this unified provider in an `Arc<dyn Provider>` trait object.
    pub fn into_arc_provider(self) -> Arc<dyn Provider> {
        Arc::new(self)
    }

    /// Execute a streaming turn returning the strongly typed [`OpenAiError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        match self {
            Self::Responses(provider) => provider.stream_turn_typed(plan, event_tx).await,
            Self::ChatCompletions(provider) => provider.stream_turn_typed(plan, event_tx).await,
        }
    }
}

impl From<OpenAiResponsesProvider> for AnyOpenAiProvider {
    fn from(provider: OpenAiResponsesProvider) -> Self {
        Self::Responses(provider)
    }
}

impl From<OpenAiChatCompletionsProvider> for AnyOpenAiProvider {
    fn from(provider: OpenAiChatCompletionsProvider) -> Self {
        Self::ChatCompletions(provider)
    }
}

#[async_trait]
impl Provider for AnyOpenAiProvider {
    fn provider_id(&self) -> &str {
        match self {
            Self::Responses(provider) => provider.provider_id(),
            Self::ChatCompletions(provider) => provider.provider_id(),
        }
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        match self {
            Self::Responses(provider) => provider.projection_constraints(plan).await,
            Self::ChatCompletions(provider) => provider.projection_constraints(plan).await,
        }
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        match self {
            Self::Responses(provider) => provider.stream_turn(plan, event_tx).await,
            Self::ChatCompletions(provider) => provider.stream_turn(plan, event_tx).await,
        }
    }
}

fn estimate_chat_plan_token_cost(
    config: &OpenAiChatCompletionsConfig,
    plan: &ProviderRequestPlan,
) -> u64 {
    let mut total_bytes: u64 = 0;

    if let Some(ref instr) = config.instructions_override {
        total_bytes = total_bytes.saturating_add(instr.len() as u64);
    }

    for msg in &plan.messages {
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } => {
                    total_bytes = total_bytes.saturating_add(text.len() as u64);
                }
                ContentBlock::Reasoning { text, .. } => {
                    if !config.compat.strip_thinking_history {
                        total_bytes = total_bytes.saturating_add(text.len() as u64);
                    }
                }
                ContentBlock::ToolCall(spec) => {
                    total_bytes = total_bytes.saturating_add(spec.tool_name.len() as u64);
                    if let Ok(serialized) = serde_json::to_string(&spec.arguments_json) {
                        total_bytes = total_bytes.saturating_add(serialized.len() as u64);
                    }
                }
                ContentBlock::ToolResult(res) => {
                    total_bytes = total_bytes.saturating_add(res.tool_name.len() as u64);
                    if let Ok(serialized) = serde_json::to_string(&res.outcome) {
                        total_bytes = total_bytes.saturating_add(serialized.len() as u64);
                    }
                }
                ContentBlock::ImageRef { media_type, .. } => {
                    total_bytes = total_bytes.saturating_add(media_type.len() as u64 + 64);
                }
                ContentBlock::ArtifactRef {
                    media_type, label, ..
                } => {
                    total_bytes = total_bytes.saturating_add(media_type.len() as u64);
                    if let Some(label_text) = label {
                        total_bytes = total_bytes.saturating_add(label_text.len() as u64);
                    }
                }
                ContentBlock::Redacted { reason, .. } => {
                    total_bytes = total_bytes.saturating_add(reason.len() as u64);
                }
            }
        }
    }

    for tool in &plan.tools {
        total_bytes = total_bytes
            .saturating_add(tool.tool_id.len() as u64)
            .saturating_add(tool.description.len() as u64);
        if let Ok(serialized) = serde_json::to_string(&tool.input_schema_json) {
            total_bytes = total_bytes.saturating_add(serialized.len() as u64);
        }
    }

    total_bytes.saturating_add(3) / 4
}

fn parse_chat_http_error_excerpt(body: &[u8]) -> (Option<String>, String) {
    const MAX_JSON_ERROR_BYTES: usize = 256 * 1024;
    if body.len() <= MAX_JSON_ERROR_BYTES {
        if let Ok(val) = serde_json::from_slice::<Value>(body) {
            if let Some(err) = val.get("error") {
                let (code, msg) = extract_chat_error_fields(Some(err), "");
                if !msg.is_empty() {
                    return (
                        code.map(|code| scrub_and_truncate_excerpt(&code, 128)),
                        scrub_and_truncate_excerpt(&msg, 512),
                    );
                }
            }
        }
    }
    let slice = body.get(..8 * 1024).unwrap_or(body);
    let text = String::from_utf8_lossy(slice);
    (None, scrub_and_truncate_excerpt(text.trim(), 512))
}
