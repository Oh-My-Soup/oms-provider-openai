//! `OpenAI` Responses SSE streaming parser, non-streaming JSON fallback parser,
//! and RFC-0001 B4 malformed native correlation enforcement (Scenario 2).
//!
//! Replay payloads are stored before the attachments that refer to them are announced.

use std::collections::{BTreeMap, BTreeSet};

use oms_contracts::{
    ConnectionEpoch, ContentDigest, ExecutionOwner, LogicalCallId, ProviderCallId, ProviderItemId,
    ReplayCompatibilityKey, TurnId,
};
use oms_provider_support::{ErrorCodeField, JsonErrorFormat};
pub use oms_provider_support::{MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, is_sse_response};
use serde::{Deserialize, Serialize};

use crate::error::OpenAiError;

mod finish;
mod output_items;
mod stream;

pub use finish::build_replay_attachments;
pub(crate) use finish::reject_cut_off_call;
pub(crate) use output_items::parse_token_usage;
pub(crate) use stream::parse_response;
pub use stream::{
    parse_responses_body, parse_responses_body_with_guard, parse_responses_stream,
    parse_responses_stream_with_guard,
};

/// Error values of Responses API responses.
pub(crate) const ERROR_FORMAT: JsonErrorFormat = JsonErrorFormat::new(ErrorCodeField::Code);

/// Whether parsing may mint a server-side continuation and, when it may, its optional expiry.
///
/// This keeps permission and TTL in one state so stateless callers cannot accidentally supply a
/// continuation TTL while disabling continuation creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContinuationPolicy {
    Disabled,
    Enabled { ttl_ms: Option<u64> },
}

impl ContinuationPolicy {
    pub const fn expiry(self, now_unix_ms: u64) -> Option<u64> {
        match self {
            Self::Disabled | Self::Enabled { ttl_ms: None } => None,
            Self::Enabled {
                ttl_ms: Some(ttl_ms),
            } => Some(now_unix_ms.saturating_add(ttl_ms)),
        }
    }

    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::Enabled { .. })
    }
}
/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s and ephemeral
/// [`oms_contracts::Continuation`]s during response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub connection_epoch: ConnectionEpoch,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    /// Injection IDs of the contributions that the server has after the request.
    pub delivered_injection_ids: BTreeSet<String>,
    pub now_unix_ms: u64,
    pub continuation_policy: ContinuationPolicy,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiCallCorrelation {
    pub logical_call_id: LogicalCallId,
    pub provider_call_id: Option<ProviderCallId>,
    pub provider_item_id: Option<ProviderItemId>,
    pub execution_owner: ExecutionOwner,
    pub tool_name: String,
}

/// Structured durable payload hashed to derive [`oms_contracts::ReplayAttachment::payload_ref`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiReplayPayload {
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub encoding_rev: String,
    pub correlations: Vec<OpenAiCallCorrelation>,
}

/// Convert a wire-supplied item index into an in-memory index.
pub(crate) fn wire_index(raw_index: u64) -> Result<usize, OpenAiError> {
    usize::try_from(raw_index).map_err(|_| {
        OpenAiError::MalformedResponse(format!(
            "item index {raw_index} exceeds the addressable range"
        ))
    })
}

/// Index after the last one in `items`.
pub(crate) fn index_after<T>(items: &BTreeMap<usize, T>) -> Result<usize, OpenAiError> {
    items.keys().next_back().map_or(Ok(0), |last| {
        last.checked_add(1).ok_or_else(|| {
            OpenAiError::MalformedResponse(format!("no item index is left after {last}"))
        })
    })
}
