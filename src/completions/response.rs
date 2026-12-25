//! SSE (`stream: true`) and non-streaming JSON response parser for Chat Completions.

use std::collections::BTreeMap;

use oms_contracts::{LogicalCallId, ProviderEvent, ProviderTurnResult, TokenUsage};
use oms_provider_support::{
    ErrorCodeField, JsonErrorFormat, MAX_SSE_BODY_BYTES, ResponseBody, SseBodyError,
    ThinkTagStreamSplitter, ThinkingCallback, parse_chat_token_usage, read_sse_body,
    scrub_error_label,
};
use serde_json::Value;
use tokio::sync::mpsc;

mod finish;

pub use self::finish::ChatCompletionsReplayPayload;
use self::finish::{aborted_chat_finish_reason, finalize_chat_turn};
use crate::{
    config::LogicalCallIdAllocator,
    error::{MalformedCorrelationKind, OpenAiError},
    parse::{ParseContext, index_after, wire_index},
    replay::ReplayPayloadStore,
    retry::EventGate,
    stream_guard::{StreamGuard, StreamGuardConfig},
};

/// Error values of Chat Completions responses.
pub(super) const CHAT_ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::CodeOrNumber).with_text_errors();

#[derive(Debug, Clone)]
struct PendingChatToolCall {
    logical_call_id: LogicalCallId,
    raw_call_id: Option<String>,
    tool_name: String,
    arguments_buf: String,
}

/// How a stream ended.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum ReplyEnd {
    #[default]
    Normal,
    /// `[DONE]` came without a finish reason, so nothing says that the calls are complete.
    OnlyDoneMarker,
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
    stream_guard: StreamGuard,
    tool_calls: BTreeMap<usize, PendingChatToolCall>,
    refusal_buf: String,
    had_refusal: bool,
    seen_any_frame: bool,
    reply_end: ReplyEnd,
}

impl ChatStreamAccumulator {
    fn with_guard(guard_config: StreamGuardConfig) -> Self {
        Self {
            stream_guard: StreamGuard::new(guard_config),
            ..Self::default()
        }
    }
}

/// Read a successful response, as a stream when it is one, and store its replay payload in
/// `replay_store`. Events are sent as the frames arrive through `event_gate`.
pub(super) async fn parse_chat_response(
    mut body: ResponseBody,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
    replay_store: &dyn ReplayPayloadStore,
    guard_config: StreamGuardConfig,
) -> Result<ProviderTurnResult, OpenAiError> {
    if !body.is_sse().await? {
        let json_bytes = body.read_to_end().await?;
        let acc = read_chat_response_body(
            &json_bytes,
            ctx,
            id_alloc,
            event_gate,
            thinking_cb,
            guard_config,
        )
        .await?;
        return finalize_chat_turn(acc, ctx, event_gate, thinking_cb, Some(replay_store)).await;
    }

    let mut frames = body.into_frames();
    let mut acc = ChatStreamAccumulator::with_guard(guard_config);
    let mut is_done = false;
    while let Some(frame) = frames.next_frame().await? {
        if process_chat_sse_frame(
            &frame.data,
            &mut acc,
            ctx,
            id_alloc,
            event_gate,
            thinking_cb,
        )
        .await?
        {
            is_done = true;
            break;
        }
    }
    finalize_chat_stream(
        acc,
        is_done,
        ctx,
        event_gate,
        thinking_cb,
        Some(replay_store),
    )
    .await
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
    parse_chat_completions_stream_with_guard(
        sse_bytes,
        ctx,
        id_alloc,
        event_tx,
        None,
        StreamGuardConfig::default(),
    )
    .await
}

/// Parse an `OpenAI` Chat Completions SSE stream with an optional live [`ThinkingCallback`].
pub async fn parse_chat_completions_stream_with_callback(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_chat_completions_stream_with_guard(
        sse_bytes,
        ctx,
        id_alloc,
        event_tx,
        thinking_cb,
        StreamGuardConfig::default(),
    )
    .await
}

/// Parse an `OpenAI` Chat Completions SSE stream with an optional live [`ThinkingCallback`] and
/// explicit [`StreamGuardConfig`].
pub async fn parse_chat_completions_stream_with_guard(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
    guard_config: StreamGuardConfig,
) -> Result<ProviderTurnResult, OpenAiError> {
    let mut event_gate = EventGate::passthrough(event_tx);
    let sse_error =
        |error: SseBodyError| OpenAiError::MalformedResponse(error.describe("Chat Completions"));
    let mut acc = ChatStreamAccumulator::with_guard(guard_config);
    let mut is_done = false;
    for frame in read_sse_body(sse_bytes).map_err(sse_error)? {
        let frame = frame.map_err(sse_error)?;
        if process_chat_sse_frame(
            &frame.data,
            &mut acc,
            ctx,
            id_alloc,
            &mut event_gate,
            thinking_cb,
        )
        .await?
        {
            is_done = true;
            break;
        }
    }

    finalize_chat_stream(acc, is_done, ctx, &mut event_gate, thinking_cb, None).await
}

async fn finalize_chat_stream(
    acc: ChatStreamAccumulator,
    is_done: bool,
    ctx: &ParseContext,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ProviderTurnResult, OpenAiError> {
    if !acc.seen_any_frame {
        return Err(OpenAiError::MalformedResponse(
            "Chat Completions SSE stream contained zero data frames".to_owned(),
        ));
    }
    // Some compatible servers leave out `[DONE]` or the finish reason, but not both.
    if !is_done && acc.finish_reason_raw.is_none() {
        return Err(OpenAiError::MalformedResponse(
            "Chat Completions SSE stream ended before a finish reason, so the reply is incomplete"
                .to_owned(),
        ));
    }
    finalize_chat_turn(acc, ctx, event_gate, thinking_cb, replay_store).await
}

async fn process_chat_sse_frame(
    data: &str,
    acc: &mut ChatStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<bool, OpenAiError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.seen_any_frame = true;
        // Some servers leave out the finish reason, and then only complete arguments count.
        if acc.finish_reason_raw.is_none() {
            acc.reply_end = ReplyEnd::OnlyDoneMarker;
        }
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid Chat SSE JSON frame: {error}"))
    })?;
    acc.seen_any_frame = true;

    if payload.get("error").is_some_and(|value| !value.is_null()) {
        let (code, message) = CHAT_ERROR_FORMAT.read_error(payload.get("error"), "Chat SSE error");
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
    ensure_chat_acknowledged(acc, ctx, event_gate).await?;

    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }

            if let Some(delta) = choice.get("delta").or_else(|| choice.get("message")) {
                ingest_chat_delta_or_message(acc, delta, id_alloc, event_gate, thinking_cb).await?;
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
    parse_chat_completions_body_with_guard(
        json_bytes,
        ctx,
        id_alloc,
        event_tx,
        None,
        StreamGuardConfig::default(),
    )
    .await
}

/// Parse a non-streaming `OpenAI` Chat Completions JSON response with an optional [`ThinkingCallback`].
pub async fn parse_chat_completions_body_with_callback(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_chat_completions_body_with_guard(
        json_bytes,
        ctx,
        id_alloc,
        event_tx,
        thinking_cb,
        StreamGuardConfig::default(),
    )
    .await
}

/// Parse a non-streaming `OpenAI` Chat Completions JSON response with an optional
/// [`ThinkingCallback`] and explicit [`StreamGuardConfig`].
pub async fn parse_chat_completions_body_with_guard(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
    guard_config: StreamGuardConfig,
) -> Result<ProviderTurnResult, OpenAiError> {
    let mut event_gate = EventGate::passthrough(event_tx);
    let acc = read_chat_response_body(
        json_bytes,
        ctx,
        id_alloc,
        &mut event_gate,
        thinking_cb,
        guard_config,
    )
    .await?;
    finalize_chat_turn(acc, ctx, &mut event_gate, thinking_cb, None).await
}

async fn read_chat_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
    guard_config: StreamGuardConfig,
) -> Result<ChatStreamAccumulator, OpenAiError> {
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
            CHAT_ERROR_FORMAT.read_error(payload.get("error"), "Chat Completions API error");
        return Err(OpenAiError::ProviderResponseFailed { code, message });
    }

    let mut acc = ChatStreamAccumulator {
        seen_any_frame: true,
        stream_guard: StreamGuard::new(guard_config),
        ..ChatStreamAccumulator::default()
    };

    if let Some(id) = payload
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
    {
        acc.response_id = Some(id.to_owned());
    }
    ensure_chat_acknowledged(&mut acc, ctx, event_gate).await?;

    if let Some(usage) = payload.get("usage").and_then(parse_chat_token_usage) {
        acc.usage = Some(usage);
    }

    if let Some(choices) = payload.get("choices").and_then(Value::as_array) {
        if let Some(choice) = choices.first() {
            if let Some(fr) = choice
                .get("finish_reason")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }
            if let Some(msg) = choice.get("message").or_else(|| choice.get("delta")) {
                ingest_chat_delta_or_message(&mut acc, msg, id_alloc, event_gate, thinking_cb)
                    .await?;
            }
        }
    }

    Ok(acc)
}

async fn ingest_chat_delta_or_message(
    acc: &mut ChatStreamAccumulator,
    obj: &Value,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenAiError> {
    if let Some(refusal) = obj.get("refusal").and_then(Value::as_str) {
        if !refusal.is_empty() {
            acc.refusal_buf.push_str(refusal);
            acc.had_refusal = true;
        }
    }
    if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            if part.get("type").and_then(Value::as_str) == Some("refusal") {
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
        }
    }

    // Gate reasoning/text healing, loop checks, and delta emission once the turn is already
    // refused, content-filtered, or cancelled.
    if acc.had_refusal
        || matches!(
            acc.finish_reason_raw.as_deref(),
            Some("content_filter" | "refusal" | "cancelled")
        )
    {
        return Ok(());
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
        emit_thinking_delta(acc, r_delta, event_gate, thinking_cb).await?;
    }

    // 2. `content` string or structured content parts routed through `ThinkTagStreamSplitter`
    // and then `StreamMarkupHealer` (catching Harmony/DSML leaks and mid-stream thinking blocks).
    if let Some(content_str) = obj.get("content").and_then(Value::as_str) {
        if !content_str.is_empty() {
            let split = acc.think_splitter.push(content_str);
            if !split.thinking_delta.is_empty() {
                emit_thinking_delta(acc, &split.thinking_delta, event_gate, thinking_cb).await?;
            }
            if !split.text_delta.is_empty() {
                emit_healed_chat_text(acc, &split.text_delta, event_gate, thinking_cb).await?;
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
                        emit_thinking_delta(acc, text, event_gate, thinking_cb).await?;
                    }
                }
                "refusal" => {
                    // Already recorded during refusal pre-scan above.
                }
                _ => {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !text.is_empty() {
                            let split = acc.think_splitter.push(text);
                            if !split.thinking_delta.is_empty() {
                                emit_thinking_delta(
                                    acc,
                                    &split.thinking_delta,
                                    event_gate,
                                    thinking_cb,
                                )
                                .await?;
                            }
                            if !split.text_delta.is_empty() {
                                emit_healed_chat_text(
                                    acc,
                                    &split.text_delta,
                                    event_gate,
                                    thinking_cb,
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
    if aborted_chat_finish_reason(acc.finish_reason_raw.as_deref()).is_some() {
        return Ok(());
    }
    if let Some(tc_arr) = obj.get("tool_calls").and_then(Value::as_array) {
        for (arr_pos, tc_item) in tc_arr.iter().enumerate() {
            let raw_id = tc_item
                .get("id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let index = match tc_item.get("index").and_then(Value::as_u64) {
                Some(raw_index) => wire_index(raw_index)?,
                None if tc_arr.len() == 1 => {
                    index_of_single_call(&acc.tool_calls, raw_id.as_deref())?
                }
                None => arr_pos,
            };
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
                        let native_id = scrub_error_label(inc);
                        return Err(OpenAiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::ConflictingCallId,
                            logical_call_ids: vec![existing.logical_call_id],
                            detail: format!(
                                "streamed tool_calls[{index}] ({}) supplied conflicting native id `{native_id}` (previously `{}`); batch rejected before execution",
                                existing.logical_call_id,
                                scrub_error_label(ex)
                            ),
                            native_call_id: Some(native_id),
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
                    event_gate,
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

/// Index of a call that arrived alone and without the `index` field, which some compatible servers
/// leave out. An ID that no call has yet starts a new call. Without an ID, the last call goes on.
fn index_of_single_call(
    tool_calls: &BTreeMap<usize, PendingChatToolCall>,
    raw_id: Option<&str>,
) -> Result<usize, OpenAiError> {
    let non_blank = |id: &str| !id.trim().is_empty();
    let Some((&last, last_call)) = tool_calls.last_key_value() else {
        return Ok(0);
    };
    let Some(id) = raw_id.filter(|id| non_blank(id)) else {
        return Ok(last);
    };
    let has_same_id = |call: &PendingChatToolCall| {
        call.raw_call_id
            .as_deref()
            .is_some_and(|known| known.trim() == id.trim())
    };
    if let Some((&index, _)) = tool_calls.iter().find(|(_, call)| has_same_id(call)) {
        return Ok(index);
    }
    if last_call.raw_call_id.as_deref().is_some_and(non_blank) {
        index_after(tool_calls)
    } else {
        Ok(last)
    }
}

async fn emit_thinking_delta(
    acc: &mut ChatStreamAccumulator,
    delta: &str,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenAiError> {
    if delta.is_empty() {
        return Ok(());
    }
    acc.stream_guard.push_reasoning(delta)?;
    record_checked_thinking_delta(acc, delta, event_gate, thinking_cb).await
}

async fn emit_healed_chat_text(
    acc: &mut ChatStreamAccumulator,
    delta: &str,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
) -> Result<(), OpenAiError> {
    if delta.is_empty() {
        return Ok(());
    }
    let healed = acc.stream_guard.push_text(delta)?;
    if !healed.thinking_delta.is_empty() {
        record_checked_thinking_delta(acc, &healed.thinking_delta, event_gate, thinking_cb).await?;
    }
    if !healed.text_delta.is_empty() {
        acc.text_buf.push_str(&healed.text_delta);
        send_chat_event(
            event_gate,
            ProviderEvent::TextDelta {
                delta: healed.text_delta,
            },
        )
        .await?;
    }
    Ok(())
}

async fn record_checked_thinking_delta(
    acc: &mut ChatStreamAccumulator,
    delta: &str,
    event_gate: &mut EventGate<'_>,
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
        event_gate,
        ProviderEvent::ReasoningDelta {
            delta: delta.to_owned(),
        },
    )
    .await
}

async fn ensure_chat_acknowledged(
    acc: &mut ChatStreamAccumulator,
    ctx: &ParseContext,
    event_gate: &mut EventGate<'_>,
) -> Result<(), OpenAiError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_chat_event(
            event_gate,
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
    event_gate: &mut EventGate<'_>,
    event: ProviderEvent,
) -> Result<(), OpenAiError> {
    event_gate.send(event).await.map_err(OpenAiError::from)
}
