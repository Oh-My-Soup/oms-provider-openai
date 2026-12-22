//! Error definitions for `oms-provider-openai` (RFC-0001 §4.4 Slot 1, B4, R19).

use std::fmt;

use oms_contracts::{ContractError, LogicalCallId};
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of a B4 malformed native correlation failure (RFC-0001 Scenario 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// Host-owned function call omitted or sent an empty/whitespace native `call_id`.
    MissingOrEmptyCallId,
    /// Two or more host-owned function calls in the same batch shared a native `call_id`.
    DuplicateCallId,
    /// Streamed deltas for the same tool call `index` supplied conflicting non-empty native `call_id`s.
    ConflictingCallId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyCallId => f.write_str("missing_or_empty_call_id"),
            Self::DuplicateCallId => f.write_str("duplicate_call_id"),
            Self::ConflictingCallId => f.write_str("conflicting_call_id"),
        }
    }
}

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

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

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
}

impl From<OpenAiError> for SdkError {
    fn from(err: OpenAiError) -> Self {
        match err {
            OpenAiError::Broker(sdk_err) => sdk_err,
            OpenAiError::Contract(contract_err) => Self::Contract(contract_err),
            OpenAiError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            OpenAiError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

const REDACTED_CREDENTIAL: &str = "[REDACTED]";
const MAX_ERROR_SCAN_BYTES: usize = 8 * 1024;

fn is_secret_token_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'-' | b'_' | b'.' | b'+' | b'/' | b'=' | b'~' | b'*' | b':'
        )
}

fn scan_secret_token_end(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while end < bytes.len() && is_secret_token_byte(bytes[end]) {
        end += 1;
    }
    while end > start && matches!(bytes[end - 1], b'.' | b',' | b';' | b':') {
        end -= 1;
    }
    end
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len() && haystack[..needle.len()].eq_ignore_ascii_case(needle)
}

fn match_named_secret_param(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const COLON_OR_EQ_KEYS: &[&[u8]] = &[
        b"x-goog-api-key",
        b"x-api-key",
        b"api_key",
        b"api-key",
        b"apikey",
    ];
    let rest = &bytes[start..];

    let (key_len, allow_colon) = if let Some(k) = COLON_OR_EQ_KEYS
        .iter()
        .find(|k| starts_with_ignore_ascii_case(rest, k))
    {
        (k.len(), true)
    } else if starts_with_ignore_ascii_case(rest, b"key") {
        (3, false)
    } else {
        return None;
    };

    let mut pos = start + key_len;
    if pos < bytes.len() && matches!(bytes[pos], b'"' | b'\'') {
        pos += 1;
    }
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
        pos += 1;
    }
    if pos >= bytes.len() {
        return None;
    }
    let sep = bytes[pos];
    if sep == b'=' || (allow_colon && sep == b':') {
        pos += 1;
    } else {
        return None;
    }
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t') {
        pos += 1;
    }
    if pos < bytes.len() && matches!(bytes[pos], b'"' | b'\'') {
        pos += 1;
    }
    // If value is itself `Bearer <tok>`, keep `Bearer ` and scrub `<tok>`.
    if starts_with_ignore_ascii_case(&bytes[pos..], b"bearer") {
        let mut ws = pos + 6;
        while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t') {
            ws += 1;
        }
        if ws > pos + 6 {
            let val_end = scan_secret_token_end(bytes, ws);
            if val_end > ws {
                return Some((ws, val_end));
            }
        }
    }
    let val_end = scan_secret_token_end(bytes, pos);
    if val_end > pos {
        Some((pos, val_end))
    } else {
        None
    }
}

/// Scrub sensitive credential patterns (`Bearer <tok>`, `sk-<tok>`, `AIza<tok>`,
/// `x-api-key: <tok>`, `x-goog-api-key: <tok>`, `api_key=<tok>`, `key=<tok>`)
/// from upstream HTTP or in-band error messages before surfacing them in typed errors.
pub(crate) fn scrub_credentials(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while i < bytes.len() {
        let prev = if i > 0 { Some(bytes[i - 1]) } else { None };
        let at_word_boundary =
            prev.is_none_or(|b| !b.is_ascii_alphanumeric() && b != b'_' && b != b'-');
        let at_prefix_boundary = prev.is_none_or(|b| !b.is_ascii_alphanumeric());

        if at_word_boundary {
            if let Some((prefix_end, val_end)) = match_named_secret_param(bytes, i) {
                out.push_str(&input[i..prefix_end]);
                out.push_str(REDACTED_CREDENTIAL);
                i = val_end;
                continue;
            }

            if starts_with_ignore_ascii_case(&bytes[i..], b"bearer") {
                let mut ws = i + 6;
                while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t') {
                    ws += 1;
                }
                if ws > i + 6 {
                    let val_end = scan_secret_token_end(bytes, ws);
                    if val_end > ws {
                        out.push_str(&input[i..ws]);
                        out.push_str(REDACTED_CREDENTIAL);
                        i = val_end;
                        continue;
                    }
                }
            }
        }

        if at_prefix_boundary {
            if bytes[i..].starts_with(b"sk-") {
                let val_end = scan_secret_token_end(bytes, i + 3);
                if val_end > i + 3 {
                    out.push_str(REDACTED_CREDENTIAL);
                    i = val_end;
                    continue;
                }
            } else if bytes[i..].starts_with(b"AIza") {
                let val_end = scan_secret_token_end(bytes, i + 4);
                if val_end > i + 4 {
                    out.push_str(REDACTED_CREDENTIAL);
                    i = val_end;
                    continue;
                }
            }
        }

        let ch = input[i..].chars().next().expect("i < bytes.len()");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Scrub credential patterns from a bounded prefix of `raw` and truncate to `max_bytes`
/// on a valid UTF-8 character boundary.
pub(crate) fn scrub_and_truncate_excerpt(raw: &str, max_bytes: usize) -> String {
    let bounded = if raw.len() <= MAX_ERROR_SCAN_BYTES {
        raw
    } else {
        let mut end = MAX_ERROR_SCAN_BYTES;
        while end > 0 && !raw.is_char_boundary(end) {
            end -= 1;
        }
        &raw[..end]
    };
    let scrubbed = scrub_credentials(bounded);
    truncate_utf8(&scrubbed, max_bytes)
}

pub(crate) fn truncate_utf8(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = s[..end].to_owned();
    out.push_str("...");
    out
}
