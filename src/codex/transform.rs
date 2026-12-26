//! `OpenAI` Codex Responses request transformer (`instructions`, `store: false`, `stream: true`,
//! `reasoning.effort`, `include`, call-ID sanitization, encrypted reasoning verbatim replay,
//! multimodal `input_image`, and optional Responses Lite shaping).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, MessageRole, ProviderRequestPlan,
    ReplayCompatibilityKey,
};
use oms_provider_support::{
    compute_projection_digest, full_history_call_ids, join_instructions,
    resolve_request_contributions, turn_local_position,
};
use serde_json::{Map, Value, json};

use super::config::{CodexModel, CodexResponsesConfig, validate_codex_routing_hint};
use crate::{
    config::{
        map_openai_cache_retention_for_model, map_openai_service_tier,
        normalize_openai_prompt_cache_key, resolve_effective_cache_retention,
        resolve_effective_service_tier,
    },
    encode::{
        EncodeOptions, encode_message_slice, encode_tool_descriptor,
        input_items::{InputItems, serialize_body},
        last_call_order,
    },
    error::OpenAiError,
    replay::{load_native_compaction_prefix, load_reasoning_items},
};

/// Always included on Codex Responses turns so stateless (`store: false`) encrypted reasoning
/// items survive across turns via [`crate::ReplayPayloadStore`].
pub(super) const INCLUDE_ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";

/// Maximum wire length of a Codex `call_id` (`OpenAI` Responses/Codex enforces 64 characters).
const MAX_CODEX_CALL_ID_LEN: usize = 64;

/// Output of [`encode_codex_responses_request`] / [`encode_codex_responses_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedCodexRequest {
    /// Serialized `OpenAI` Codex Responses JSON request body.
    pub body: Value,
    /// Exact JSON text of verbatim items (encrypted reasoning or native compaction) in
    /// `body["input"]`, by index.
    pub verbatim_input: BTreeMap<usize, String>,
    /// Whether `body["input"]` contains at least one replayed encrypted reasoning item.
    pub(crate) has_encrypted_reasoning_input: bool,
    /// Effective validated model identifier requested on the wire.
    pub effective_model: CodexModel,
    /// Effective `service_tier` wire value (e.g. `"priority"`, `"ultrafast"`, `"flex"`), if set.
    pub service_tier: Option<&'static str>,
    /// Projection digest covering all canonical messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Delivered prompt contribution injection IDs for this request.
    pub delivered_injection_ids: BTreeSet<String>,
}

impl EncodedCodexRequest {
    /// Serialize the wire bytes of `body`, preserving exact JSON text of `verbatim_input` items.
    pub fn body_bytes(&self) -> Result<Vec<u8>, OpenAiError> {
        serialize_body(&self.body, &self.verbatim_input)
            .map_err(|error| OpenAiError::Json(error.to_string()))
    }

    /// Whether the request asks for encrypted reasoning or replays stored encrypted reasoning items.
    pub(crate) fn uses_encrypted_reasoning(&self) -> bool {
        let requests_encrypted_reasoning = self
            .body
            .get("include")
            .and_then(Value::as_array)
            .is_some_and(|entries| {
                entries
                    .iter()
                    .any(|entry| entry.as_str() == Some(INCLUDE_ENCRYPTED_REASONING))
            });
        requests_encrypted_reasoning || self.has_encrypted_reasoning_input
    }
}

/// Normalize a requested reasoning effort for the `OpenAI` Codex Responses backend.
///
/// Accepts `"none"`, `"minimal"`, `"low"`, `"medium"`, `"high"`, and `"xhigh"` (with `"max"`
/// mapped to `"xhigh"`). Returns `None` when disabled (`"off"`, `"disabled"`, or empty) or
/// unrecognized.
pub fn normalize_codex_reasoning_effort(effort: &str) -> Option<&'static str> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "none" => Some("none"),
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

fn validate_codex_sampling_options(options: &EncodeOptions<'_>) -> Result<(), OpenAiError> {
    let Some(sampling) = options
        .request_options
        .and_then(|request_options| request_options.sampling.as_ref())
    else {
        return Ok(());
    };
    let unsupported = if sampling.temperature().is_some() {
        Some("temperature")
    } else if sampling.top_p().is_some() {
        Some("top_p")
    } else if sampling.top_k().is_some() {
        Some("top_k")
    } else if sampling.max_output_tokens().is_some() {
        Some("max_output_tokens")
    } else if !sampling.stop_sequences().is_empty() {
        Some("stop_sequences")
    } else {
        None
    };
    match unsupported {
        Some(parameter) => Err(OpenAiError::InvalidConfig(format!(
            "Codex Responses does not support sampling parameter `{parameter}`"
        ))),
        None => Ok(()),
    }
}

/// Sanitize a tool `call_id` to conform to the `OpenAI` Codex 64-character and `[a-zA-Z0-9_-]`
/// constraints while preserving collision resistance deterministically.
///
/// Valid IDs of at most 64 characters are returned unchanged. Any other ID gets a hash of its
/// whole text, because IDs such as `call_a|item_1` and `call_a|item_2` name different calls.
pub fn sanitize_codex_call_id(raw_call_id: &str) -> String {
    if raw_call_id.is_empty() {
        let digest = ContentDigest::sha256_of(b"empty");
        let short_hash: String = digest.as_hex().chars().take(12).collect();
        return format!("call_{short_hash}");
    }
    let sanitized: String = raw_call_id
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = sanitized.trim_end_matches('_');
    if !trimmed.is_empty() && trimmed.len() <= MAX_CODEX_CALL_ID_LEN && trimmed == raw_call_id {
        return trimmed.to_owned();
    }
    let digest = ContentDigest::sha256_of(raw_call_id.as_bytes());
    let hash_suffix: String = digest.as_hex().chars().take(12).collect();
    let effective_base = if trimmed.is_empty() { "call" } else { trimmed };
    let max_prefix = MAX_CODEX_CALL_ID_LEN
        .saturating_sub(hash_suffix.len())
        .saturating_sub(1);
    let prefix: String = effective_base.chars().take(max_prefix).collect();
    format!("{prefix}_{hash_suffix}")
}

/// Resolve the effective model name for a Codex Responses request (`plan.model` falls back to
/// `config.model`).
pub fn effective_codex_model<'a>(
    config: &'a CodexResponsesConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Resolve and validate the effective model name for a Codex request fail-closed (`CS-34`).
pub(super) fn validated_effective_codex_model(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
) -> Result<CodexModel, OpenAiError> {
    if plan.model.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(
            "model must not contain ASCII control characters".to_owned(),
        ));
    }
    CodexModel::new(effective_codex_model(config, plan))
}

/// Deterministically compute the projection digest for `covered_entries` under
/// [`CodexResponsesConfig`].
pub fn compute_codex_projection_digest(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    let reasoning_effort = config
        .reasoning_effort
        .as_deref()
        .and_then(normalize_codex_reasoning_effort);
    compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for(effective_codex_model(config, plan)),
        [
            ("model", json!(effective_codex_model(config, plan))),
            ("instructions_override", json!(config.instructions_override)),
            ("reasoning_effort", json!(reasoning_effort)),
            ("responses_lite", json!(config.responses_lite)),
        ],
    )
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenAI` Codex Responses JSON request.
pub fn encode_codex_responses_request(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedCodexRequest, OpenAiError> {
    encode_codex_responses_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenAI` Codex Responses JSON request with
/// explicit encoding options (contributions, image resolver, model request options, replay store).
///
/// Guarantees of the Codex Responses transformer:
/// - `store` is ALWAYS `false` and `previous_response_id` is NEVER emitted.
/// - `stream` is ALWAYS `true`.
/// - System instructions (config override + `SystemInstructions` contributions + any
///   `MessageRole::System` canonical messages) are hoisted into `instructions` (or a leading
///   `developer` item in Responses Lite mode) so `role: "system"` never appears in Codex `input`.
/// - `include` always contains `"reasoning.encrypted_content"` (deduplicated with `extra_include`).
/// - Unsupported Codex parameters (`max_output_tokens`, `max_completion_tokens`, `temperature`,
///   `top_p`, `top_k`, `stop`) are rejected before encoding.
pub fn encode_codex_responses_request_with_options(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedCodexRequest, OpenAiError> {
    encode_codex_responses_request_internal(config, plan, options, false)
}

pub(super) fn encode_codex_responses_request_internal(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
    omit_encrypted_reasoning: bool,
) -> Result<EncodedCodexRequest, OpenAiError> {
    config.validate()?;
    if let Some(request_options) = options.request_options {
        request_options.validate()?;
    }
    validate_codex_sampling_options(options)?;

    let model = validated_effective_codex_model(config, plan)?;
    let effective_service_tier = resolve_effective_service_tier(
        config.service_tier,
        options
            .request_options
            .map(|request_opts| request_opts.service_tier),
    );
    let service_tier = map_openai_service_tier(effective_service_tier);
    validate_codex_routing_hint(model.as_str(), service_tier)?;
    let compat_key = config.compatibility_key_for(model.as_str());
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let next_projection_digest = compute_codex_projection_digest(config, plan, &covered_entries);

    let omit_reasoning = omit_encrypted_reasoning || options.omit_encrypted_reasoning;
    let effective_options = EncodeOptions {
        omit_encrypted_reasoning: omit_reasoning,
        ..*options
    };
    let (instructions, mut input, delivered_injection_ids) =
        build_codex_input_and_instructions(config, plan, &compat_key, &effective_options)?;

    sanitize_input_call_ids(&mut input.items);

    let mut body = Map::new();
    body.insert("model".to_owned(), Value::String(model.as_str().to_owned()));
    body.insert("store".to_owned(), Value::Bool(false));
    body.insert("stream".to_owned(), Value::Bool(true));

    if let Some(tier) = service_tier {
        body.insert("service_tier".to_owned(), Value::String(tier.to_owned()));
    }
    let effective_cache_retention = resolve_effective_cache_retention(
        config.cache_retention,
        options
            .request_options
            .map(|request_opts| request_opts.cache_retention),
    );
    if let Some(cache_retention) =
        map_openai_cache_retention_for_model(effective_cache_retention, model.as_str())
    {
        body.insert(
            "prompt_cache_retention".to_owned(),
            Value::String(cache_retention.to_owned()),
        );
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

    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    if let Some(verbosity) = config.text_verbosity {
        body.insert(
            "text".to_owned(),
            json!({ "verbosity": verbosity.as_str() }),
        );
    }

    let reasoning_effort = config
        .reasoning_effort
        .as_deref()
        .and_then(normalize_codex_reasoning_effort);
    if reasoning_effort.is_some() || config.responses_lite {
        let mut reasoning_obj = Map::new();
        if let Some(effort) = reasoning_effort {
            reasoning_obj.insert("effort".to_owned(), Value::String(effort.to_owned()));
            if effort != "none" {
                if let Some(summary) = config.reasoning_summary {
                    reasoning_obj.insert(
                        "summary".to_owned(),
                        Value::String(summary.as_str().to_owned()),
                    );
                }
            }
        }
        if config.responses_lite {
            reasoning_obj.insert("context".to_owned(), Value::String("all_turns".to_owned()));
        }
        if !reasoning_obj.is_empty() {
            body.insert("reasoning".to_owned(), Value::Object(reasoning_obj));
        }
    }

    let include_entries = collect_codex_include(&config.extra_include, !omit_reasoning);
    if !include_entries.is_empty() {
        body.insert(
            "include".to_owned(),
            Value::Array(include_entries.into_iter().map(Value::String).collect()),
        );
    }

    if config.responses_lite {
        apply_codex_responses_lite_shape(&mut body, &mut input, instructions.as_deref());
    } else {
        body.insert(
            "instructions".to_owned(),
            Value::String(instructions.unwrap_or_default()),
        );
        body.insert("input".to_owned(), Value::Array(input.items));
    }

    Ok(EncodedCodexRequest {
        body: Value::Object(body),
        verbatim_input: input.verbatim,
        has_encrypted_reasoning_input: input.has_encrypted_reasoning,
        effective_model: model,
        service_tier,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        delivered_injection_ids,
    })
}

/// Shared transcript/contribution/instructions builder used by both Codex turns and Codex remote
/// compaction so prefixes remain byte-aligned.
pub(super) fn build_codex_input_and_instructions(
    config: &CodexResponsesConfig,
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    options: &EncodeOptions<'_>,
) -> Result<(Option<String>, InputItems, BTreeSet<String>), OpenAiError> {
    let call_id_by_logical = full_history_call_ids(&plan.messages)?;

    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        None,
    )?;

    // Codex rejects `role: "system"` inside `input`; hoist only text while handling every
    // canonical content variant explicitly.
    let mut hoisted_system_texts: Vec<String> = contributions.system.clone();
    let mut non_system_messages: Vec<CanonicalMessage> = Vec::with_capacity(plan.messages.len());
    for message in &plan.messages {
        if message.role == MessageRole::System {
            for block in &message.content {
                match block {
                    ContentBlock::Text { text } => {
                        let trimmed = text.trim();
                        if !trimmed.is_empty() {
                            hoisted_system_texts.push(trimmed.to_owned());
                        }
                    }
                    ContentBlock::ImageRef { .. }
                    | ContentBlock::ArtifactRef { .. }
                    | ContentBlock::Redacted { .. }
                    | ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
        } else {
            non_system_messages.push(message.clone());
        }
    }

    let instructions = join_instructions(
        config.instructions_override.as_deref(),
        &hoisted_system_texts,
    );

    let reasoning_items = match options.replay_store {
        Some(store) if !options.omit_encrypted_reasoning => {
            load_reasoning_items(plan, compat_key, store)
        }
        _ => HashMap::new(),
    };

    let mut input = InputItems::default();
    for text in &contributions.prefix {
        input.push_user_text(text);
    }

    let consumed_prefix = if let Some((consumed, compaction)) = options
        .replay_store
        .and_then(|store| load_native_compaction_prefix(plan, compat_key, store))
    {
        input
            .push_compaction_history(&compaction.replacement_history, &compaction.verbatim_items)?;
        consumed
    } else {
        0usize
    };

    // Map consumed entry count from `plan.messages` onto `non_system_messages` by skipping
    // messages whose entry_id belonged to the compacted prefix.
    let compacted_entry_ids: HashSet<u64> = plan
        .messages
        .get(..consumed_prefix)
        .unwrap_or_default()
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let remaining_non_system: Vec<CanonicalMessage> = if compacted_entry_ids.is_empty() {
        non_system_messages
    } else {
        non_system_messages
            .into_iter()
            .filter(|message| !compacted_entry_ids.contains(&message.entry_id))
            .collect()
    };

    let (earlier, current) = remaining_non_system
        .split_at_checked(turn_local_position(&remaining_non_system))
        .unwrap_or((&remaining_non_system, &[]));
    let mut expected_call_order =
        last_call_order(plan.messages.get(..consumed_prefix).unwrap_or_default());
    encode_message_slice(
        earlier,
        &call_id_by_logical,
        &mut expected_call_order,
        &reasoning_items,
        options,
        &mut input,
    )?;
    for text in &contributions.turn_local {
        input.push_user_text(text);
    }
    encode_message_slice(
        current,
        &call_id_by_logical,
        &mut expected_call_order,
        &reasoning_items,
        options,
        &mut input,
    )?;

    Ok((instructions, input, contributions.delivered_injection_ids))
}

pub(super) fn collect_codex_include(
    extra_include: &[String],
    include_encrypted_reasoning: bool,
) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<String> = Vec::with_capacity(extra_include.len().saturating_add(1));
    if include_encrypted_reasoning && seen.insert(INCLUDE_ENCRYPTED_REASONING.to_owned()) {
        out.push(INCLUDE_ENCRYPTED_REASONING.to_owned());
    }
    for entry in extra_include {
        let trimmed = entry.trim();
        if !trimmed.is_empty()
            && (include_encrypted_reasoning || trimmed != INCLUDE_ENCRYPTED_REASONING)
            && seen.insert(trimmed.to_owned())
        {
            out.push(trimmed.to_owned());
        }
    }
    out
}

pub(super) fn sanitize_input_call_ids(items: &mut [Value]) {
    for item in items {
        if let Some(obj) = item.as_object_mut() {
            if let Some(raw_id) = obj.get("call_id").and_then(Value::as_str) {
                let sanitized = sanitize_codex_call_id(raw_id);
                if sanitized != raw_id {
                    obj.insert("call_id".to_owned(), Value::String(sanitized));
                }
            }
        }
    }
}

/// Apply the Codex Responses Lite body contract in place:
/// - Strips pinned `detail` from all `input_image` parts (message content and tool outputs).
/// - Moves non-empty `instructions` into a leading `developer` message item.
/// - Moves top-level `tools` into a leading `additional_tools` developer item and omits `tools`.
/// - Forces `parallel_tool_calls: false` and `tool_choice: "auto"`.
pub(super) fn apply_codex_responses_lite_shape(
    body: &mut Map<String, Value>,
    input: &mut InputItems,
    instructions: Option<&str>,
) {
    strip_input_image_details(&mut input.items);

    let declared_tools = match body.remove("tools") {
        Some(Value::Array(tools)) => tools,
        _ => Vec::new(),
    };
    body.remove("instructions");
    body.insert("parallel_tool_calls".to_owned(), Value::Bool(false));
    body.insert("tool_choice".to_owned(), Value::String("auto".to_owned()));

    let mut leading: Vec<Value> = Vec::with_capacity(2);
    leading.push(json!({
        "type": "additional_tools",
        "role": "developer",
        "tools": declared_tools,
    }));
    if let Some(instr) = instructions.map(str::trim).filter(|text| !text.is_empty()) {
        leading.push(json!({
            "type": "message",
            "role": "developer",
            "content": [{ "type": "input_text", "text": instr }],
        }));
    }

    let shift = leading.len();
    let shifted_verbatim: BTreeMap<usize, String> = input
        .verbatim
        .iter()
        .map(|(&index, raw)| (index.saturating_add(shift), raw.clone()))
        .collect();
    input.verbatim = shifted_verbatim;

    let mut combined = leading;
    combined.append(&mut input.items);
    body.insert("input".to_owned(), Value::Array(combined));
}

fn strip_input_image_details(items: &mut [Value]) {
    for item in items {
        let Some(obj) = item.as_object_mut() else {
            continue;
        };
        for field_name in ["content", "output"] {
            if let Some(Value::Array(parts)) = obj.get_mut(field_name) {
                for part in parts {
                    if let Some(part_obj) = part.as_object_mut() {
                        if part_obj.get("type").and_then(Value::as_str) == Some("input_image") {
                            part_obj.remove("detail");
                        }
                    }
                }
            }
        }
    }
}
