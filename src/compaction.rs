//! `OpenAI` Responses remote compaction (`/v1/responses/compact`), preserving encrypted and
//! opaque compaction items verbatim as durable [`ReplayMode::NativeCompaction`] attachments
//! (RFC-0001 §4.4 Slot 1, R19, B5, `CS-34`, `CS-37`).

use std::collections::BTreeMap;

use oms_contracts::{
    ContentDigest, ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderRequestPlan, ReplayAttachment,
    ReplayCompatibilityKey, ReplayMode, TokenUsage, TurnId,
};
use oms_provider_support::{MAX_SSE_BODY_BYTES, store_verified_payload};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::{
    config::{OpenAiResponsesConfig, PROVIDER_MODULE_ID, normalize_openai_prompt_cache_key},
    encode::{
        EncodeOptions, build_responses_compaction_input_and_instructions,
        compute_projection_digest, effective_model, input_items::serialize_body,
    },
    error::OpenAiError,
    parse::{ERROR_FORMAT, parse_token_usage},
    replay::{ReplayPayloadStore, response_output_items},
};

/// Maximum UTF-8 byte length for bounded compaction header/correlation tokens (`CS-37`).
const MAX_COMPACTION_TOKEN_BYTES: usize = 256;

/// Options controlling an `OpenAI` Responses remote compaction (`/v1/responses/compact`) request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponsesCompactionOptions {
    /// Optional additional compaction guidance appended to the request instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_instructions: Option<String>,
    /// Optional logical compaction operation identifier forwarded via `x-client-request-id` and
    /// recorded in [`ResponsesCompactionReplayPayload`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<String>,
    /// Optional `previous_response_id` anchor when compacting a server-stored Responses chain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
}

impl ResponsesCompactionOptions {
    /// Construct default empty compaction options.
    pub const fn new() -> Self {
        Self {
            extra_instructions: None,
            operation_id: None,
            previous_response_id: None,
        }
    }

    /// Append extra instructions for remote compaction.
    pub fn with_extra_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.extra_instructions = Some(instructions.into());
        self
    }

    /// Attach a logical compaction operation identifier.
    pub fn with_operation_id(mut self, operation_id: impl Into<String>) -> Self {
        self.operation_id = Some(operation_id.into());
        self
    }

    /// Attach a `previous_response_id` anchor for `/v1/responses/compact`.
    pub fn with_previous_response_id(mut self, previous_response_id: impl Into<String>) -> Self {
        self.previous_response_id = Some(previous_response_id.into());
        self
    }
}

/// Encoded request body and metadata for an `OpenAI` `/v1/responses/compact` POST.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedResponsesCompactionRequest {
    /// Serialized `JSON` request body for `/v1/responses/compact`.
    pub body: Value,
    /// Exact `JSON` text of verbatim input items (encrypted reasoning or prior compaction items)
    /// inside `body["input"]`, keyed by array index.
    pub verbatim_input: BTreeMap<usize, String>,
    /// Whether input contains replayed encrypted reasoning (excluding native compaction items).
    pub(crate) has_encrypted_reasoning_input: bool,
    /// Whether the compact request replays a prior encrypted native compaction checkpoint.
    pub(crate) has_native_compaction_input: bool,
    /// Effective model identifier requested on the wire.
    pub effective_model: String,
    /// Optional validated logical compaction operation identifier.
    pub operation_id: Option<String>,
    /// Projection digest covering `plan.messages`.
    pub base_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping the resulting [`ReplayMode::NativeCompaction`] attachment.
    pub compatibility_key: ReplayCompatibilityKey,
}

impl EncodedResponsesCompactionRequest {
    /// Serialize the wire bytes of `body`, preserving exact `JSON` text of `verbatim_input` items.
    pub fn body_bytes(&self) -> Result<Vec<u8>, OpenAiError> {
        serialize_body(&self.body, &self.verbatim_input)
            .map_err(|error| OpenAiError::Json(error.to_string()))
    }

    pub(crate) const fn uses_encrypted_reasoning(&self) -> bool {
        self.has_encrypted_reasoning_input || self.has_native_compaction_input
    }
}

/// Authoritative compaction item returned by `OpenAI` `/v1/responses/compact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ResponsesCompactionItem {
    /// Encrypted compaction item (`type: "compaction"`, non-empty `encrypted_content`).
    EncryptedCompaction {
        /// Optional server item ID (for example `cmp_...`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Opaque encrypted compaction payload returned by the server.
        encrypted_content: String,
        /// Optional creator attribution echoed by `OpenAI` (`created_by`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        created_by: Option<String>,
    },
    /// Summary-style compaction item (`type: "compaction_summary"`).
    CompactionSummary {
        /// Optional server item ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Human-readable summary text when provided.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
        /// Optional encrypted compaction blob when accompanying the summary.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
    /// Forward-compatible opaque compaction item (`type: "compaction_*"` with opaque payload).
    Opaque {
        /// Wire item `type` string returned by the server.
        item_type: String,
        /// Optional server item ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Exact raw `JSON` representation preserved for verbatim replay.
        raw_json: String,
    },
}

/// Durable payload persisted in [`ReplayPayloadStore`] for a [`ReplayMode::NativeCompaction`]
/// attachment produced by `OpenAI` `/v1/responses/compact`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponsesCompactionReplayPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<String>,
    /// Filtered replacement history items returned by `/v1/responses/compact`.
    pub replacement_history: Vec<Value>,
    /// Exact raw `JSON` text of kept items by index in `replacement_history`, preserving
    /// encrypted/opaque compaction items byte-for-byte on subsequent replay.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub verbatim_items: BTreeMap<usize, String>,
    pub compaction_item: ResponsesCompactionItem,
}

/// Parsed result of an `OpenAI` Responses remote compaction (`/v1/responses/compact`) call.
#[derive(Debug, Clone, PartialEq)]
pub struct ResponsesCompactionResult {
    /// Optional server compaction response identifier (`id`).
    pub response_id: Option<String>,
    /// Filtered replacement history items (`compaction`, `compaction_summary`, opaque compaction
    /// items, and kept `user`/`assistant` messages).
    pub replacement_history: Vec<Value>,
    /// Exact raw `JSON` text of kept items by index in `replacement_history`.
    pub verbatim_items: BTreeMap<usize, String>,
    /// Extracted authoritative compaction item.
    pub compaction_item: ResponsesCompactionItem,
    /// Optional token usage reported by `/v1/responses/compact`.
    pub usage: Option<TokenUsage>,
    /// Durable [`ReplayAttachment`] (`ReplayMode::NativeCompaction`) referencing the persisted
    /// compaction payload when a [`ReplayPayloadStore`] was supplied.
    pub replay_attachment: Option<ReplayAttachment>,
}

/// Validate a bounded header/identifier token fail-closed (`CS-34`, `CS-37`).
pub(crate) fn validate_compaction_token(field: &str, raw: &str) -> Result<String, OpenAiError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} must not contain ASCII control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_COMPACTION_TOKEN_BYTES {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} length must be 1..={MAX_COMPACTION_TOKEN_BYTES} bytes"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Encode an `OpenAI` Responses remote compaction (`/v1/responses/compact`) request body from a
/// canonical [`ProviderRequestPlan`].
pub fn encode_responses_compaction_request(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    encode_options: &EncodeOptions<'_>,
    compaction_options: &ResponsesCompactionOptions,
) -> Result<EncodedResponsesCompactionRequest, OpenAiError> {
    config.validate()?;

    let operation_id = compaction_options
        .operation_id
        .as_deref()
        .map(|raw| validate_compaction_token("operation_id", raw))
        .transpose()?;
    let previous_response_id = compaction_options
        .previous_response_id
        .as_deref()
        .map(|raw| validate_compaction_token("previous_response_id", raw))
        .transpose()?;

    let model = effective_model(config, plan).to_owned();
    let compat_key = config.compatibility_key_for(&model);
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let base_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    let (base_instructions, input) = build_responses_compaction_input_and_instructions(
        config,
        plan,
        &compat_key,
        encode_options,
    )?;

    let extra_trimmed = compaction_options
        .extra_instructions
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let instructions = match (base_instructions, extra_trimmed) {
        (Some(base), Some(extra)) => Some(format!("{base}\n\n{extra}")),
        (Some(base), None) => Some(base),
        (None, Some(extra)) => Some(extra.to_owned()),
        (None, None) => None,
    };

    let has_native_compaction_input = input.items.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("compaction")
            && item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|content| !content.is_empty())
    });
    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.clone()));
    body.insert("input".to_owned(), Value::Array(input.items));
    if let Some(instr) = instructions {
        body.insert("instructions".to_owned(), Value::String(instr));
    }
    if let Some(prev_id) = previous_response_id {
        body.insert("previous_response_id".to_owned(), Value::String(prev_id));
    }
    if let Some(prompt_cache_key) = plan
        .cache_routing_key
        .as_ref()
        .and_then(|routing_key| normalize_openai_prompt_cache_key(routing_key.as_str()))
    {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(prompt_cache_key),
        );
    }

    Ok(EncodedResponsesCompactionRequest {
        body: Value::Object(body),
        verbatim_input: input.verbatim,
        has_encrypted_reasoning_input: input.has_encrypted_reasoning,
        has_native_compaction_input,
        effective_model: model,
        operation_id,
        base_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
    })
}

/// Parse an `OpenAI` `/v1/responses/compact` `JSON` response body fail-closed (`CS-34`, `CS-37`)
/// and optionally persist a [`ReplayMode::NativeCompaction`] [`ReplayAttachment`] into
/// `replay_store`.
pub fn parse_responses_compaction_response(
    json_bytes: &[u8],
    turn_id: TurnId,
    encoded: &EncodedResponsesCompactionRequest,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ResponsesCompactionResult, OpenAiError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "OpenAI compaction response length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid OpenAI compaction JSON body: {error}"))
    })?;
    if !payload.is_object() {
        return Err(OpenAiError::MalformedResponse(
            "expected top-level JSON object for OpenAI compaction response".to_owned(),
        ));
    }
    if payload.get("error").is_some_and(|value| !value.is_null()) && payload.get("output").is_none()
    {
        let (code, message) =
            ERROR_FORMAT.read_error(payload.get("error"), "OpenAI compaction error");
        return Err(OpenAiError::ProviderResponseFailed { code, message });
    }

    let response_id = payload
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);

    let raw_output = payload
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            OpenAiError::MalformedResponse(
                "OpenAI compaction response missing `output` array".to_owned(),
            )
        })?;

    let raw_item_texts = std::str::from_utf8(json_bytes).map_or_default(response_output_items);

    let mut replacement_history: Vec<Value> = Vec::new();
    let mut verbatim_items: BTreeMap<usize, String> = BTreeMap::new();
    let mut latest_compaction: Option<ResponsesCompactionItem> = None;

    for (raw_idx, item) in raw_output.iter().enumerate() {
        if !item.is_object() || !should_keep_compact_output_item(item) {
            continue;
        }
        let raw_text = raw_item_texts.get(raw_idx).copied();
        let kept_idx = replacement_history.len();
        if let Some(compaction_item) = extract_responses_compaction_item(item, raw_text) {
            latest_compaction = Some(compaction_item);
            if let Some(exact_json) = raw_text {
                verbatim_items.insert(kept_idx, exact_json.to_owned());
            }
        } else if is_compaction_type(item) {
            // Malformed compaction item (for example `type: "compaction"` with empty
            // `encrypted_content`) must never be silently forwarded into replacement history.
            continue;
        }
        replacement_history.push(item.clone());
    }

    let compaction_item = latest_compaction.ok_or_else(|| {
        OpenAiError::MalformedResponse(
            "OpenAI compaction response missing valid `compaction` or `compaction_summary` item"
                .to_owned(),
        )
    })?;

    let usage = payload.get("usage").and_then(parse_token_usage);

    let replay_attachment = if let Some(store) = replay_store {
        let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
        let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
            .unwrap_or_else(|_| semver::Version::new(0, 1, 0));
        let replay_payload = ResponsesCompactionReplayPayload {
            response_id: response_id.clone(),
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            model: encoded.effective_model.clone(),
            operation_id: encoded.operation_id.clone(),
            replacement_history: replacement_history.clone(),
            verbatim_items: verbatim_items.clone(),
            compaction_item: compaction_item.clone(),
        };
        let bytes = serde_json::to_vec(&replay_payload)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(Some(store), bytes)?;
        Some(ReplayAttachment {
            owner,
            format_version,
            scope: format!("turn:{}:native_compaction", turn_id.as_u64()),
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.base_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::NativeCompaction,
        })
    } else {
        None
    };

    Ok(ResponsesCompactionResult {
        response_id,
        replacement_history,
        verbatim_items,
        compaction_item,
        usage,
        replay_attachment,
    })
}

fn is_compaction_type(item: &Value) -> bool {
    item.get("type")
        .and_then(Value::as_str)
        .is_some_and(|item_type| {
            item_type == "compaction"
                || item_type == "compaction_summary"
                || item_type.starts_with("compaction_")
        })
}

fn should_keep_compact_output_item(item: &Value) -> bool {
    let Some(item_type) = item.get("type").and_then(Value::as_str) else {
        return false;
    };
    if is_compaction_type(item) {
        return true;
    }
    if item_type == "message" {
        return matches!(
            item.get("role").and_then(Value::as_str),
            Some("user" | "assistant")
        );
    }
    false
}

fn extract_responses_compaction_item(
    item: &Value,
    raw_json: Option<&str>,
) -> Option<ResponsesCompactionItem> {
    let item_type = item.get("type").and_then(Value::as_str)?;
    let id = item
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    match item_type {
        "compaction" => {
            let encrypted_content = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())?
                .to_owned();
            let created_by = item
                .get("created_by")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(ToOwned::to_owned);
            Some(ResponsesCompactionItem::EncryptedCompaction {
                id,
                encrypted_content,
                created_by,
            })
        }
        "compaction_summary" => {
            let summary = item
                .get("summary")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .or_else(|| {
                    item.get("text")
                        .and_then(Value::as_str)
                        .filter(|value| !value.trim().is_empty())
                })
                .map(ToOwned::to_owned);
            let encrypted_content = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
                .map(ToOwned::to_owned);
            if summary.is_none() && encrypted_content.is_none() {
                return None;
            }
            Some(ResponsesCompactionItem::CompactionSummary {
                id,
                summary,
                encrypted_content,
            })
        }
        other if other.starts_with("compaction_") => {
            let has_opaque_payload = ["encrypted_content", "opaque_payload", "data"]
                .into_iter()
                .any(|field| {
                    item.get(field).is_some_and(|val| match val {
                        Value::String(text) => !text.trim().is_empty(),
                        Value::Object(map) => !map.is_empty(),
                        _ => false,
                    })
                });
            if !has_opaque_payload {
                return None;
            }
            let exact_json = raw_json
                .map(ToOwned::to_owned)
                .or_else(|| serde_json::to_string(item).ok())?;
            Some(ResponsesCompactionItem::Opaque {
                item_type: other.to_owned(),
                id,
                raw_json: exact_json,
            })
        }
        _ => None,
    }
}
