//! `oms-provider-openai` — `OpenAI` Responses API Provider for OMS v2 (Slot 1,
//! RFC-0001 v5 §§4.4 Slot 1, 7 Phase 1D, R9–R11, R19, B4, B5, Scenarios 2 & 12).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Brokered HTTP & Credential Isolation (`R19`, `B5`)**: Uses exclusively
//!   [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   with explicit [`oms_contracts::RedirectPolicy::DenyAll`] (or `SameOriginOnly`).
//!   Never holds or logs raw API keys or bearer tokens.
//! - **Strict Correlation Separation & B4 Enforcement (Scenario 2)**: Separates
//!   checked monotonic `LogicalCallId`, native `ProviderCallId`, native
//!   `ProviderItemId`, and `ExecutionOwner`; rejects batches with duplicate or
//!   missing/empty native `call_id`s before execution without fabricating synthetic IDs.
//! - **Valid Continuation & Clean Full-History Fallback (Scenario 12)**: Uses
//!   `previous_response_id` + delta items when continuation is unexpired and matches
//!   the prefix projection digest; cleanly drops `previous_response_id` and falls back
//!   to full canonical replay with zero duplication and zero plaintext downgrade of
//!   encrypted/signed payloads when expired, invalidated or lost by the server.
//! - **Encrypted reasoning**: Reasoning items with `encrypted_content` are kept in a
//!   [`ReplayPayloadStore`] and sent back as the text that arrived, but only for the same
//!   endpoint, account and model family.
//! - **Streaming**: Events are sent as the response arrives, for both APIs.

#![forbid(unsafe_code)]

pub mod any_provider;
pub mod codex;
pub mod compaction;
pub mod completions;
pub mod config;
pub mod encode;
pub mod endpoint;
pub mod error;
pub mod parse;
pub mod provider;
pub mod quota;
pub mod replay;
pub mod retry;
pub mod stream_guard;

pub use any_provider::AnyOpenAiProvider;
pub use codex::{
    CODEX_CLIENT_VERSION, CODEX_ORIGINATOR, ChatGptAccountId, CodexAttestationProvider,
    CodexCompactionItem, CodexCompactionOptions, CodexCompactionReplayPayload,
    CodexCompactionResult, CodexReasoningSummary, CodexResponsesConfig, CodexResponsesProvider,
    CodexTextVerbosity, DEFAULT_CODEX_COMPAT_CLASS, DEFAULT_CODEX_ENCODING_REV,
    EncodedCodexCompactionRequest, EncodedCodexRequest, MAX_ATTESTATION_HEADER_BYTES,
    MAX_CODEX_HEADER_BYTES, MAX_EXTRA_INCLUDE_ITEMS, OPENAI_CODEX_RESPONSES_API_FAMILY,
    StaticCodexAttestationProvider, codex_headers, codex_routing_hint,
    compute_codex_projection_digest, effective_codex_model, encode_codex_compaction_request,
    encode_codex_responses_request, encode_codex_responses_request_with_options,
    normalize_codex_reasoning_effort, parse_codex_compaction_response, sanitize_codex_call_id,
};
#[cfg(feature = "oms-auth")]
pub use codex::{codex_broker_registration_spec, codex_quota_broker_registration_spec};
pub use compaction::{
    EncodedResponsesCompactionRequest, ResponsesCompactionItem, ResponsesCompactionOptions,
    ResponsesCompactionReplayPayload, ResponsesCompactionResult,
    encode_responses_compaction_request, parse_responses_compaction_response,
};
pub use completions::{
    ChatCompletionsCompat, ChatCompletionsReplayPayload, CompatOptions, DEFAULT_CHAT_COMPAT_CLASS,
    DEFAULT_CHAT_ENCODING_REV, DEFAULT_OPENAI_CHAT_COMPLETIONS_ENDPOINT,
    EncodedChatCompletionsRequest, MaxTokensField, OPENAI_CHAT_COMPLETIONS_API_FAMILY,
    OpenAiChatCompletionsConfig, OpenAiChatCompletionsProvider, ThinkSplitChunk,
    ThinkTagStreamSplitter, ThinkingCallback, compute_chat_projection_digest, effective_chat_model,
    encode_chat_completions_request, encode_chat_completions_request_with_options,
    encode_chat_tool_descriptor, parse_chat_completions_body,
    parse_chat_completions_body_with_callback, parse_chat_completions_body_with_guard,
    parse_chat_completions_stream, parse_chat_completions_stream_with_callback,
    parse_chat_completions_stream_with_guard, strip_leading_think_tags,
};
pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_CODEX_RESPONSES_ENDPOINT, DEFAULT_COMPAT_CLASS,
    DEFAULT_CONTINUATION_TTL_MS, DEFAULT_ENCODING_REV, DEFAULT_OPENAI_RESPONSES_ENDPOINT,
    DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock, LogicalCallIdAllocator,
    MAX_OPENAI_PROMPT_CACHE_KEY_LEN, OPENAI_RESPONSES_API_FAMILY, OpenAiResponsesConfig,
    PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, StaticEpochProvider, SystemClock,
    map_openai_cache_retention, map_openai_service_tier, model_family,
    normalize_openai_prompt_cache_key, parse_openai_cache_retention, parse_openai_service_tier,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedResponsesRequest, FallbackReason,
    InMemoryContributionResolver, RequestReplayStrategy, compute_projection_digest,
    effective_model, encode_responses_request, encode_responses_request_with_options,
    encode_tool_descriptor, encode_tool_outcome, normalize_responses_reasoning_effort,
};
pub use endpoint::{
    DEFAULT_CODEX_BASE_URL, DEFAULT_CODEX_COMPACT_ENDPOINT,
    DEFAULT_CODEX_RESET_CREDITS_CONSUME_ENDPOINT, DEFAULT_CODEX_RESET_CREDITS_ENDPOINT,
    DEFAULT_CODEX_USAGE_ENDPOINT, DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT, OpenAiApiKind,
    is_official_codex_endpoint, normalize_canonical_codex_usage_base_url,
    resolve_chat_completions_endpoint, resolve_codex_compact_endpoint,
    resolve_codex_reset_credits_consume_endpoint, resolve_codex_reset_credits_endpoint,
    resolve_codex_responses_endpoint, resolve_codex_usage_endpoint,
    resolve_responses_compact_endpoint, resolve_responses_endpoint,
};
pub use error::{MalformedCorrelationKind, OpenAiError};
pub use oms_contracts::ProviderEvent as ProviderStreamEvent;
pub use oms_provider_support::{
    DsmlHealMode, EncodedImageBlock, HarmonyLeakDetection, HarmonySignal, HarmonySignalClass,
    HarmonySurface, ImageDetail, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, StreamHealChunk, StreamHealConfig, StreamMarkupHealer,
    ThinkingLoopConfig, ThinkingLoopDetection, ThinkingLoopDetector, ThinkingLoopKind,
};
pub use oms_sdk::Provider as ModelProvider;
pub use parse::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, OpenAiCallCorrelation, OpenAiReplayPayload,
    ParseContext, build_replay_attachments, is_sse_response, parse_responses_body,
    parse_responses_body_with_guard, parse_responses_stream, parse_responses_stream_with_guard,
};
pub use provider::OpenAiResponsesProvider;
pub use quota::{
    CodexResetConsumeResult, CodexResetCredit, CodexResetCreditList, MAX_QUOTA_RESPONSE_BYTES,
    MAX_QUOTA_WINDOWS, MAX_RESET_CREDITS, OpenAiQuotaFetcher, OpenAiQuotaFetcherConfig,
    ProviderQuotaSnapshot, QuotaCreditBalance, QuotaResetCredits, QuotaSource, QuotaStatus,
    QuotaUnit, QuotaWindow, parse_codex_reset_credits_json, parse_codex_usage_json,
    parse_openai_duration_ms, parse_rate_limit_headers, pick_soonest_expiring_credit,
};
pub use replay::{InMemoryReplayPayloadStore, ReplayPayloadStore, SignedReasoningPayload};
pub use retry::{RetrySleeper, TokioRetrySleeper};
pub use stream_guard::StreamGuardConfig;
