//! Request encoding for `/v1/chat/completions`.
//!
//! History can have calls of a provider without native IDs, after a provider switch. Such a call
//! and its result get the same derived ID, only in the request (see [`full_history_call_ids`]).

use std::collections::{HashMap, HashSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, MessageRole,
    ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey, ToolCallSpec, ToolDescriptor,
    ToolOutcome, ToolOutput, ToolResultBlock,
};
use oms_provider_support::{
    MissingNativeCallId, compute_projection_digest, encode_tool_outcome, extract_host_call_order,
    full_history_call_ids, join_instructions, order_tool_results, resolve_request_contributions,
    scrub_error_label, strip_leading_think_tags, turn_local_position,
};
use serde_json::{Map, Value, json};

use super::config::{ChatCompletionsCompat, OpenAiChatCompletionsConfig};
use crate::{
    config::{
        is_official_openai_endpoint, map_openai_cache_retention_for_model, map_openai_service_tier,
    },
    encode::{EncodeOptions, resolve_image_block},
    error::{MalformedCorrelationKind, OpenAiError},
};

/// Maximum number of stop sequences forwarded on `OpenAI` Chat Completions (`stop`).
const MAX_OPENAI_CHAT_STOP_SEQUENCES: usize = 4;

fn validate_chat_sampling_options(options: &EncodeOptions<'_>) -> Result<(), OpenAiError> {
    let Some(sampling) = options
        .request_options
        .and_then(|request_options| request_options.sampling.as_ref())
    else {
        return Ok(());
    };
    if sampling.top_k().is_some() {
        return Err(OpenAiError::InvalidConfig(
            "Chat Completions does not support sampling parameter `top_k`".to_owned(),
        ));
    }
    if sampling.stop_sequences().len() > MAX_OPENAI_CHAT_STOP_SEQUENCES {
        return Err(OpenAiError::InvalidConfig(format!(
            "Chat Completions supports at most {MAX_OPENAI_CHAT_STOP_SEQUENCES} `stop_sequences`"
        )));
    }
    Ok(())
}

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
    compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for(effective_chat_model(config, plan)),
        [
            ("model", json!(effective_chat_model(config, plan))),
            ("instructions_override", json!(config.instructions_override)),
            ("compat", json!(config.compat)),
        ],
    )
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
    if let Some(request_options) = options.request_options {
        request_options.validate()?;
    }
    validate_chat_sampling_options(options)?;

    let compat_key = config.compatibility_key_for(effective_chat_model(config, plan));
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let next_projection_digest = compute_chat_projection_digest(config, plan, &covered_entries);

    // Global lookup of host-owned LogicalCallId -> ProviderCallId across canonical history.
    let call_id_by_logical = full_history_call_ids(&plan.messages)?;

    // Collect embedded injection IDs so frozen contributions are never duplicated.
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

    let dev_or_sys_role = if config.compat.supports_developer_role {
        "developer"
    } else {
        "system"
    };

    let mut wire_messages: Vec<Value> = Vec::new();

    // Prepend instructions_override + SystemInstructions contributions.
    if let Some(instr) = join_instructions(
        config.instructions_override.as_deref(),
        &contributions.system,
    ) {
        wire_messages.push(json!({
            "role": dev_or_sys_role,
            "content": instr,
        }));
    }

    // The other prompt contributions are data from modules such as memory, so they do not get the
    // authority of the system or developer role (RFC-0001 §4.4 Slot 2). Turn-local ones go after
    // the earlier exchanges, next to the user message of the turn.
    let user_message = |text: &String| json!({ "role": "user", "content": text });
    wire_messages.extend(contributions.prefix.iter().map(user_message));

    let (earlier, current) = plan
        .messages
        .split_at_checked(turn_local_position(&plan.messages))
        .unwrap_or((&plan.messages, &[]));
    let mut expected_call_order = Vec::new();
    // Tool messages cannot have images, so a user message has them after the last tool reply.
    let mut tool_images: Vec<Value> = Vec::new();
    encode_chat_message_slice(
        earlier,
        &config.compat,
        &call_id_by_logical,
        &mut expected_call_order,
        options,
        &mut tool_images,
        &mut wire_messages,
    )?;
    if !contributions.turn_local.is_empty() {
        flush_tool_images(&mut tool_images, &mut wire_messages);
        wire_messages.extend(contributions.turn_local.iter().map(user_message));
    }
    encode_chat_message_slice(
        current,
        &config.compat,
        &call_id_by_logical,
        &mut expected_call_order,
        options,
        &mut tool_images,
        &mut wire_messages,
    )?;
    flush_tool_images(&mut tool_images, &mut wire_messages);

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

    let effective_max_output_tokens = options
        .request_options
        .and_then(|request_opts| request_opts.sampling.as_ref()?.max_output_tokens())
        .or(config.max_output_tokens);
    if let Some(max_tokens) = effective_max_output_tokens {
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

    if let Some(request_opts) = options.request_options {
        if config.compat.supports_openai_request_fields
            || is_official_openai_endpoint(&config.endpoint_url)
        {
            if let Some(service_tier) = map_openai_service_tier(request_opts.service_tier) {
                body.insert(
                    "service_tier".to_owned(),
                    Value::String(service_tier.to_owned()),
                );
            }
            if let Some(cache_retention) = map_openai_cache_retention_for_model(
                request_opts.cache_retention,
                effective_chat_model(config, plan),
            ) {
                body.insert(
                    "prompt_cache_retention".to_owned(),
                    Value::String(cache_retention.to_owned()),
                );
            }
        }
        if let Some(sampling) = &request_opts.sampling {
            if let Some(temperature) = sampling.temperature() {
                body.insert("temperature".to_owned(), json!(temperature));
            }
            if let Some(top_p) = sampling.top_p() {
                body.insert("top_p".to_owned(), json!(top_p));
            }
            if !sampling.stop_sequences().is_empty() {
                body.insert("stop".to_owned(), json!(sampling.stop_sequences()));
            }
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

enum ChatContentPart {
    Text(String),
    Image(Value),
}

fn encode_chat_message_slice(
    messages: &[CanonicalMessage],
    compat: &ChatCompletionsCompat,
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &mut Vec<(LogicalCallId, Option<ProviderCallId>)>,
    options: &EncodeOptions<'_>,
    tool_images: &mut Vec<Value>,
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenAiError> {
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

                let mut parts: Vec<ChatContentPart> = Vec::new();
                let mut has_images = false;
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => {
                            parts.push(ChatContentPart::Text(text.clone()));
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            if let Some(encoded_img) =
                                resolve_image_block(blob_ref, media_type, options)?
                            {
                                parts.push(ChatContentPart::Image(
                                    encoded_img.to_openai_chat_image_url_block(),
                                ));
                                has_images = true;
                            } else {
                                parts.push(ChatContentPart::Text(format!(
                                    "[image_ref: {media_type} {blob_ref}]"
                                )));
                            }
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            parts.push(ChatContentPart::Text(format!(
                                "[artifact: {display_label} ({media_type})]"
                            )));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            parts.push(ChatContentPart::Text(format!("[redacted: {reason}]")));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::Reasoning { .. }
                        | ContentBlock::ToolCall(_) => {}
                    }
                }

                if !parts.is_empty() || inline_tool_results.is_empty() {
                    let content_value = if has_images {
                        let content_arr: Vec<Value> = parts
                            .into_iter()
                            .map(|part| match part {
                                ChatContentPart::Text(text) => json!({
                                    "type": "text",
                                    "text": text,
                                }),
                                ChatContentPart::Image(image_block) => image_block,
                            })
                            .collect();
                        Value::Array(content_arr)
                    } else {
                        let joined = parts
                            .into_iter()
                            .filter_map(|part| match part {
                                ChatContentPart::Text(text) => Some(text),
                                ChatContentPart::Image(_) => None,
                            })
                            .collect::<Vec<_>>()
                            .join("\n");
                        Value::String(joined)
                    };
                    flush_tool_images(tool_images, out_messages);
                    out_messages.push(json!({
                        "role": role_str,
                        "content": content_value,
                    }));
                }

                if !inline_tool_results.is_empty() {
                    emit_ordered_chat_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        expected_call_order,
                        options,
                        tool_images,
                        out_messages,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                flush_tool_images(tool_images, out_messages);
                *expected_call_order = extract_host_call_order(msg);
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
                    let native_call_id = call_id_by_logical
                        .get(&spec.logical_call_id)
                        .or(spec.provider_call_id.as_ref())
                        .map(|id| id.as_str().trim())
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| OpenAiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![spec.logical_call_id],
                            native_call_id: None,
                            detail: format!(
                                "cannot replay host tool call `{}` ({}) without native ProviderCallId",
                                scrub_error_label(&spec.tool_name),
                                spec.logical_call_id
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
                    expected_call_order,
                    options,
                    tool_images,
                    out_messages,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn flush_tool_images(tool_images: &mut Vec<Value>, out_messages: &mut Vec<Value>) {
    if tool_images.is_empty() {
        return;
    }
    out_messages.push(json!({
        "role": "user",
        "content": std::mem::take(tool_images),
    }));
}

fn emit_ordered_chat_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    options: &EncodeOptions<'_>,
    tool_images: &mut Vec<Value>,
    out_messages: &mut Vec<Value>,
) -> Result<(), OpenAiError> {
    let ordered = order_tool_results(results, call_id_by_logical, expected_call_order).map_err(
        |MissingNativeCallId { result }| OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![result.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot encode tool message for `{}` ({}) without native ProviderCallId",
                scrub_error_label(&result.tool_name),
                result.logical_call_id
            ),
        },
    )?;

    for (native_id, result) in ordered {
        let first_image = tool_images.len();
        let content = encode_chat_tool_outcome(&result.outcome, options, tool_images)?;
        // The images of several calls share one message, so the model needs to know whose they are.
        if tool_images.len() > first_image {
            let label =
                json!({ "type": "text", "text": format!("Images of tool call {native_id}:") });
            tool_images.insert(first_image, label);
        }
        out_messages.push(json!({
            "role": "tool",
            "tool_call_id": native_id,
            "content": content,
        }));
    }

    Ok(())
}

fn encode_chat_tool_outcome(
    outcome: &ToolOutcome,
    options: &EncodeOptions<'_>,
    trailing_image_blocks: &mut Vec<Value>,
) -> Result<String, OpenAiError> {
    if let ToolOutcome::Completed { output } = outcome {
        if chat_tool_output_has_images(output) {
            let mut text_segments: Vec<String> = Vec::new();
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } => text_segments.push(text.clone()),
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        if let Some(encoded_img) =
                            resolve_image_block(blob_ref, media_type, options)?
                        {
                            trailing_image_blocks
                                .push(encoded_img.to_openai_chat_image_url_block());
                        } else {
                            text_segments.push(format!("[image_ref: {media_type} {blob_ref}]"));
                        }
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let display = label.as_deref().unwrap_or(blob_ref.as_str());
                        text_segments.push(format!("[artifact: {display} ({media_type})]"));
                    }
                    ContentBlock::Redacted { reason, .. } => {
                        text_segments.push(format!("[redacted: {reason}]"));
                    }
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            let joined = text_segments.join("\n");
            return if joined.is_empty() {
                Ok("(see attached image)".to_owned())
            } else {
                Ok(joined)
            };
        }
    }
    Ok(encode_tool_outcome(outcome))
}

fn chat_tool_output_has_images(output: &ToolOutput) -> bool {
    output
        .content_blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::ImageRef { .. }))
}
