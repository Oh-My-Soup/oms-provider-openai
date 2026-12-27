//! `OpenAI` Codex remote compaction helper (`/responses/compact`), preserving encrypted
//! compaction payloads as durable `ReplayMode::NativeCompaction` attachments.

use std::collections::BTreeMap;

use oms_contracts::{
    ModuleId, PROVIDER_ATTACHMENT_VERSION, ProviderRequestPlan, ReplayAttachment,
    ReplayCompatibilityKey, ReplayMode, TokenUsage, TurnId,
};
use oms_provider_support::{MAX_SSE_BODY_BYTES, store_verified_payload};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{
    config::{
        CodexHeaderValue, CodexModel, CodexResponsesConfig, validate_codex_routing_hint,
        validate_header_token,
    },
    transform::{
        apply_codex_responses_lite_shape, build_codex_input_and_instructions,
        collect_codex_include, compute_codex_projection_digest, sanitize_input_call_ids,
        validated_effective_codex_model,
    },
};
use crate::{
    config::{PROVIDER_MODULE_ID, normalize_openai_prompt_cache_key},
    encode::{EncodeOptions, input_items::serialize_body},
    endpoint::resolve_codex_compact_endpoint,
    error::OpenAiError,
    parse::{ERROR_FORMAT, parse_token_usage},
    replay::{ReplayPayloadStore, response_output_items},
};

/// Options controlling a Codex remote compaction (`/responses/compact`) request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodexCompactionOptions {
    /// Optional additional compaction guidance appended to the request instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra_instructions: Option<String>,
    /// Optional validated logical compaction operation identifier for correlation diagnostics.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<CodexHeaderValue>,
}

impl CodexCompactionOptions {
    /// Construct default empty compaction options.
    pub const fn new() -> Self {
        Self {
            extra_instructions: None,
            operation_id: None,
        }
    }

    /// Append extra instructions for remote compaction.
    pub fn with_extra_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.extra_instructions = Some(instructions.into());
        self
    }

    /// Attach a validated logical compaction operation identifier.
    pub fn with_operation_id(
        mut self,
        operation_id: impl Into<String>,
    ) -> Result<Self, OpenAiError> {
        let value = operation_id.into();
        validate_header_token("operation_id", &value)?;
        self.operation_id = Some(CodexHeaderValue::new(value.trim())?);
        Ok(self)
    }
}

/// Encoded request body and metadata for a Codex `/responses/compact` POST.
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedCodexCompactionRequest {
    /// Serialized JSON request body for `/responses/compact`.
    pub body: Value,
    /// Exact JSON text of encrypted reasoning items in `body["input"]`, by index.
    pub verbatim_input: BTreeMap<usize, String>,
    /// Whether input contains replayed encrypted reasoning (excluding native compaction items).
    pub(crate) has_encrypted_reasoning_input: bool,
    /// Whether the compact request replays a prior encrypted native compaction checkpoint.
    pub(crate) has_native_compaction_input: bool,
    /// Effective validated model identifier requested on the wire.
    pub effective_model: CodexModel,
    /// Optional validated logical compaction operation identifier forwarded via
    /// `x-client-request-id` and persisted in [`CodexCompactionReplayPayload`].
    pub operation_id: Option<CodexHeaderValue>,
    /// Projection digest covering `plan.messages`.
    pub base_projection_digest: oms_contracts::ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping the resulting `NativeCompaction` replay attachment.
    pub compatibility_key: ReplayCompatibilityKey,
}

impl EncodedCodexCompactionRequest {
    /// Serialize the wire bytes of `body`, preserving exact JSON text of `verbatim_input` items.
    pub fn body_bytes(&self) -> Result<Vec<u8>, OpenAiError> {
        serialize_body(&self.body, &self.verbatim_input)
            .map_err(|error| OpenAiError::Json(error.to_string()))
    }

    pub(crate) fn requests_encrypted_reasoning(&self) -> bool {
        self.body
            .get("include")
            .and_then(Value::as_array)
            .is_some_and(|entries| {
                entries.iter().any(|entry| {
                    entry.as_str() == Some(super::transform::INCLUDE_ENCRYPTED_REASONING)
                })
            })
    }

    pub(crate) fn uses_encrypted_reasoning(&self) -> bool {
        self.has_encrypted_reasoning_input
            || self.has_native_compaction_input
            || self.requests_encrypted_reasoning()
    }
}

/// Compaction item returned by `OpenAI` / Codex `/responses/compact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CodexCompactionItem {
    /// Classic encrypted compaction item (`type: "compaction"`, `encrypted_content`).
    EncryptedCompaction {
        /// Optional server item ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Opaque encrypted compaction blob returned by the server.
        encrypted_content: String,
    },
    /// Summary-style compaction item (`type: "compaction_summary"`).
    CompactionSummary {
        /// Optional server item ID.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Human-readable summary text when provided.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        summary: Option<String>,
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
/// attachment produced by Codex remote compaction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodexCompactionReplayPayload {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub model: String,
    /// Optional validated logical compaction operation identifier supplied on the request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation_id: Option<String>,
    pub replacement_history: Vec<Value>,
    /// Exact raw `JSON` text of kept items by index in `replacement_history`, preserving
    /// encrypted/opaque compaction items byte-for-byte on subsequent replay.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub verbatim_items: BTreeMap<usize, String>,
    pub compaction_item: CodexCompactionItem,
}

/// Parsed result of a Codex remote compaction (`/responses/compact`) call.
#[derive(Debug, Clone, PartialEq)]
pub struct CodexCompactionResult {
    /// Filtered replacement history items (`compaction`, `compaction_summary`, opaque compaction
    /// items, and kept `user`/`assistant` messages).
    pub replacement_history: Vec<Value>,
    /// Exact raw `JSON` text of kept items by index in `replacement_history`.
    pub verbatim_items: BTreeMap<usize, String>,
    /// Extracted authoritative compaction item (`compaction`, `compaction_summary`, or opaque
    /// `compaction_*`).
    pub compaction_item: CodexCompactionItem,
    /// Optional token usage reported by `/responses/compact`.
    pub usage: Option<TokenUsage>,
    /// Durable [`ReplayAttachment`] (`ReplayMode::NativeCompaction`) referencing the persisted
    /// compaction payload when a [`ReplayPayloadStore`] was supplied.
    pub replay_attachment: Option<ReplayAttachment>,
}

/// Encode a Codex remote compaction (`/responses/compact`) request body from a canonical
/// [`ProviderRequestPlan`].
pub fn encode_codex_compaction_request(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
    encode_options: &EncodeOptions<'_>,
    compaction_options: &CodexCompactionOptions,
) -> Result<EncodedCodexCompactionRequest, OpenAiError> {
    config.validate()?;

    let model = validated_effective_codex_model(config, plan)?;
    validate_codex_routing_hint(model.as_str(), None)?;
    let operation_id = compaction_options.operation_id.clone();
    let compat_key = config.compatibility_key_for(model.as_str());
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let base_projection_digest = compute_codex_projection_digest(config, plan, &covered_entries);

    // Stored reasoning goes only to the endpoint that returned it. A separate compaction endpoint
    // can be another server, so its key matches no stored item.
    let compact_endpoint = config.effective_compact_endpoint();
    let mut replay_key = compat_key.clone();
    if compact_endpoint != resolve_codex_compact_endpoint(&config.endpoint_url) {
        replay_key.endpoint = compact_endpoint;
    }

    let effective_options = if encode_options.omit_encrypted_reasoning {
        EncodeOptions {
            replay_store: None,
            ..*encode_options
        }
    } else {
        *encode_options
    };
    let (base_instructions, mut input, _delivered) =
        build_codex_input_and_instructions(config, plan, &replay_key, &effective_options)?;
    let has_native_compaction_input = input.items.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("compaction")
            && item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|content| !content.is_empty())
    });
    sanitize_input_call_ids(&mut input.items);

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

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.as_str().to_owned()));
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

    if config.responses_lite {
        body.insert("reasoning".to_owned(), json!({ "context": "all_turns" }));
        body.insert(
            "include".to_owned(),
            Value::Array(
                collect_codex_include(
                    &config.extra_include,
                    !encode_options.omit_encrypted_reasoning,
                )
                .into_iter()
                .map(Value::String)
                .collect(),
            ),
        );
        apply_codex_responses_lite_shape(&mut body, &mut input, instructions.as_deref());
    } else {
        if let Some(instr) = instructions {
            body.insert("instructions".to_owned(), Value::String(instr));
        }
        body.insert("input".to_owned(), Value::Array(input.items));
    }

    Ok(EncodedCodexCompactionRequest {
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

/// Parse a Codex `/responses/compact` JSON response body fail-closed (`CS-34`, `CS-37`) and
/// optionally persist a [`ReplayMode::NativeCompaction`] [`ReplayAttachment`] into `replay_store`.
pub fn parse_codex_compaction_response(
    json_bytes: &[u8],
    turn_id: TurnId,
    encoded: &EncodedCodexCompactionRequest,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<CodexCompactionResult, OpenAiError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "Codex compaction response length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid Codex compaction JSON body: {error}"))
    })?;
    if !payload.is_object() {
        return Err(OpenAiError::MalformedResponse(
            "expected top-level JSON object for Codex compaction response".to_owned(),
        ));
    }
    if payload.get("error").is_some_and(|value| !value.is_null()) && payload.get("output").is_none()
    {
        let (code, message) =
            ERROR_FORMAT.read_error(payload.get("error"), "Codex compaction error");
        return Err(OpenAiError::ProviderResponseFailed { code, message });
    }

    let raw_output = payload
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            OpenAiError::MalformedResponse(
                "Codex compaction response missing `output` array".to_owned(),
            )
        })?;

    let raw_item_texts = std::str::from_utf8(json_bytes).map_or_default(response_output_items);

    let mut replacement_history: Vec<Value> = Vec::new();
    let mut verbatim_items: BTreeMap<usize, String> = BTreeMap::new();
    let mut latest_compaction: Option<CodexCompactionItem> = None;

    for (raw_idx, item) in raw_output.iter().enumerate() {
        if !item.is_object() || !should_keep_compact_output_item(item) {
            continue;
        }
        let raw_text = raw_item_texts.get(raw_idx).copied();
        let kept_idx = replacement_history.len();
        if let Some(compaction_item) = extract_compaction_item(item, raw_text) {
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
            "Codex compaction response missing valid `compaction` or `compaction_summary` item"
                .to_owned(),
        )
    })?;

    let usage = payload.get("usage").and_then(parse_token_usage);

    let replay_attachment = if let Some(store) = replay_store {
        let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
        let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
            .unwrap_or_else(|_| semver::Version::new(0, 1, 0));
        let replay_payload = CodexCompactionReplayPayload {
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            model: encoded.effective_model.as_str().to_owned(),
            operation_id: encoded
                .operation_id
                .as_ref()
                .map(|operation_id| operation_id.as_str().to_owned()),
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

    Ok(CodexCompactionResult {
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

fn extract_compaction_item(item: &Value, raw_json: Option<&str>) -> Option<CodexCompactionItem> {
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
            Some(CodexCompactionItem::EncryptedCompaction {
                id,
                encrypted_content,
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
            let has_encrypted_content = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .is_some_and(|value| !value.trim().is_empty());
            if summary.is_none() && !has_encrypted_content {
                return None;
            }
            Some(CodexCompactionItem::CompactionSummary { id, summary })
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
            Some(CodexCompactionItem::Opaque {
                item_type: other.to_owned(),
                id,
                raw_json: exact_json,
            })
        }
        _ => None,
    }
}
