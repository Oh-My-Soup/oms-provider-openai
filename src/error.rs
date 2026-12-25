//! Error definitions for `oms-provider-openai` (RFC-0001 §4.4 Slot 1, B4, R19).

use oms_contracts::{ContractError, LogicalCallId};
pub use oms_provider_support::MalformedCorrelationKind;
use oms_provider_support::{
    HarmonyLeakDetection, ImageEncodeError, LogicalCallIdsExhausted, ResponseFrameError,
    StreamReceiverClosed, ThinkingLoopDetection, ThinkingLoopKind, UnresolvedContribution,
    WireCallIdConflict, scrub_error_label,
};
use oms_sdk::SdkError;
use thiserror::Error;

/// Typed errors produced by [`crate::OpenAiResponsesProvider`], request encoding,
/// and SSE/JSON response parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum OpenAiError {
    /// RFC-0001 B4 / Scenario 2: Provider batch contained duplicate or missing/empty
    /// native `call_id`s on host-owned function calls.
    ///
    /// Distinct internal [`LogicalCallId`]s are assigned for diagnostics, and the
    /// malformed batch is rejected BEFORE execution without fabricating synthetic
    /// native call IDs.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Checked non-wrapping `LogicalCallId` allocation overflowed `u64::MAX`.
    #[error("checked logical call ID overflow: {0}")]
    IdOverflow(String),

    /// Invalid provider configuration or forbidden redirect policy.
    #[error("invalid OpenAI Responses provider config: {0}")]
    InvalidConfig(String),

    /// HTTP credential broker returned a non-2xx status code.
    #[error("OpenAI Responses HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
    },

    /// Provider emitted an explicit `response.failed` or `error` event.
    #[error("OpenAI Responses provider failed (code={code:?}): {message}")]
    ProviderResponseFailed {
        code: Option<String>,
        message: String,
    },

    /// Response body or SSE stream was syntactically or semantically malformed.
    #[error("malformed OpenAI Responses payload: {0}")]
    MalformedResponse(String),

    /// Streaming reasoning output triggered [`oms_provider_support::ThinkingLoopDetector`].
    #[error("degenerate thinking loop detected ({kind:?}): {detection}")]
    ThinkingLoopDetected {
        detection: ThinkingLoopDetection,
        kind: Option<ThinkingLoopKind>,
    },

    /// Unhealed Harmony protocol control-token or tool-recipient leak was detected.
    #[error(
        "Harmony protocol leak detected on {:?} ({} signal(s))",
        .0.surface,
        .0.signals.len()
    )]
    HarmonyLeakDetected(HarmonyLeakDetection),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// The request must contain a prompt contribution whose text is gone.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Multimodal inline image validation, resolution, or base64 encoding failure.
    #[error("image encoding error: {0}")]
    ImageEncode(#[from] ImageEncodeError),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl OpenAiError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }

    /// Returns `true` if this error aborted a stream due to a degenerate thinking loop.
    pub const fn is_thinking_loop_detected(&self) -> bool {
        matches!(self, Self::ThinkingLoopDetected { .. })
    }

    /// Return the underlying [`ThinkingLoopDetection`] when this error is
    /// [`Self::ThinkingLoopDetected`].
    pub const fn thinking_loop_detection(&self) -> Option<ThinkingLoopDetection> {
        match self {
            Self::ThinkingLoopDetected { detection, .. } => Some(*detection),
            _ => None,
        }
    }

    /// Returns `true` if this error rejected unhealed Harmony protocol leakage.
    pub const fn is_harmony_leak_detected(&self) -> bool {
        matches!(self, Self::HarmonyLeakDetected(_))
    }

    /// Whether the server no longer has the response that the request continues.
    ///
    /// The server rejects such a request before it generates anything, so sending the full
    /// history instead does not repeat work.
    pub fn is_lost_response(&self) -> bool {
        let is_lost_code = |code: Option<&str>| {
            code.is_some_and(|code| {
                code.eq_ignore_ascii_case("previous_response_not_found")
                    || code.eq_ignore_ascii_case("response_not_found")
            })
        };
        match self {
            Self::HttpStatus {
                status: status @ (400 | 404),
                provider_code,
                body_excerpt,
            } => {
                let message = body_excerpt.to_ascii_lowercase();
                is_lost_code(provider_code.as_deref())
                    || message.contains("previous_response_not_found")
                    || message.contains("previous_response_id")
                    || message.contains("previous response")
                    || (*status == 404
                        && (message.contains("not found") || message.contains("expired")))
            }
            Self::ProviderResponseFailed { code, .. } => is_lost_code(code.as_deref()),
            _ => false,
        }
    }

    /// Whether the server refused encrypted reasoning: it cannot read an item, it wants the
    /// output that followed one, or the model or server does not support them.
    pub(crate) fn is_rejected_reasoning(&self) -> bool {
        const INVALID_CONTENT: &str = "invalid_encrypted_content";
        match self {
            Self::HttpStatus {
                status: 400,
                provider_code,
                body_excerpt,
            } => {
                let message = body_excerpt.to_ascii_lowercase();
                provider_code.as_deref() == Some(INVALID_CONTENT)
                    || message.contains("encrypted")
                    || message.contains("required following item")
                    || message.contains("include")
            }
            Self::ProviderResponseFailed { code, .. } => code.as_deref() == Some(INVALID_CONTENT),
            _ => false,
        }
    }
}

impl From<ResponseFrameError> for OpenAiError {
    fn from(error: ResponseFrameError) -> Self {
        match error {
            ResponseFrameError::Transport(sdk_error) => Self::Broker(sdk_error),
            ResponseFrameError::Utf8(utf8_error) => Self::MalformedResponse(utf8_error.to_string()),
        }
    }
}

impl From<WireCallIdConflict> for OpenAiError {
    fn from(error: WireCallIdConflict) -> Self {
        Self::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::DuplicateCallId,
            logical_call_ids: vec![error.logical_call_id],
            native_call_id: Some(scrub_error_label(error.call_id.as_str())),
            detail: error.to_string(),
        }
    }
}

impl From<LogicalCallIdsExhausted> for OpenAiError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<StreamReceiverClosed> for OpenAiError {
    fn from(_: StreamReceiverClosed) -> Self {
        Self::StreamReceiverClosed
    }
}

impl From<OpenAiError> for SdkError {
    fn from(err: OpenAiError) -> Self {
        match err {
            OpenAiError::Broker(sdk_err) => sdk_err,
            OpenAiError::Contract(contract_err) => Self::Contract(contract_err),
            OpenAiError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            OpenAiError::ImageEncode(ref img_err) => match img_err {
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(err.to_string()),
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. } => {
                    Self::InvalidArgument(err.to_string())
                }
                ImageEncodeError::DigestMismatch(_) => Self::Internal(err.to_string()),
            },
            OpenAiError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}
