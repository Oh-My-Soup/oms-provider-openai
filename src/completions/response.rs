//! SSE (`stream: true`) and non-streaming JSON response parser for Chat Completions.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayMode, TokenUsage, ToolCallSpec, TurnId,
};
use oms_provider_support::{
    ErrorCodeField, JsonErrorFormat, MAX_SSE_BODY_BYTES, NativeCall, NativeCallIdFault,
    ResponseBody, SseBodyError, ThinkTagStreamSplitter, ThinkingCallback, check_native_call_ids,
    parse_chat_token_usage, read_sse_body, scrub_error_label, store_verified_payload,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{MalformedCorrelationKind, OpenAiError},
    parse::{OpenAiCallCorrelation, ParseContext, index_after, reject_cut_off_call, wire_index},
    replay::ReplayPayloadStore,
};

/// Error values of Chat Completions responses.
pub(super) const CHAT_ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::CodeOrNumber).with_text_errors();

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
    tool_calls: BTreeMap<usize, PendingChatToolCall>,
    refusal_buf: String,
    had_refusal: bool,
    seen_any_frame: bool,
    reply_end: ReplyEnd,
}

/// Read a successful response, as a stream when it is one, and store its replay payload in
/// `replay_store`. Events are sent as the frames arrive.
pub(super) async fn parse_chat_response(
    mut body: ResponseBody,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
    replay_store: &dyn ReplayPayloadStore,
) -> Result<ProviderTurnResult, OpenAiError> {
    if !body.is_sse().await? {
        let json_bytes = body.read_to_end().await?;
        let acc =
            read_chat_response_body(&json_bytes, ctx, id_alloc, event_tx, thinking_cb).await?;
        return finalize_chat_turn(acc, ctx, event_tx, thinking_cb, Some(replay_store)).await;
    }

    let mut frames = body.into_frames();
    let mut acc = ChatStreamAccumulator::default();
    let mut is_done = false;
    while let Some(frame) = frames.next_frame().await? {
        if process_chat_sse_frame(&frame.data, &mut acc, ctx, id_alloc, event_tx, thinking_cb)
            .await?
        {
            is_done = true;
            break;
        }
    }
    finalize_chat_stream(acc, is_done, ctx, event_tx, thinking_cb, Some(replay_store)).await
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
    let sse_error =
        |error: SseBodyError| OpenAiError::MalformedResponse(error.describe("Chat Completions"));
    let mut acc = ChatStreamAccumulator::default();
    let mut is_done = false;
    for frame in read_sse_body(sse_bytes).map_err(sse_error)? {
        let frame = frame.map_err(sse_error)?;
        if process_chat_sse_frame(&frame.data, &mut acc, ctx, id_alloc, event_tx, thinking_cb)
            .await?
        {
            is_done = true;
            break;
        }
    }

    finalize_chat_stream(acc, is_done, ctx, event_tx, thinking_cb, None).await
}

async fn finalize_chat_stream(
    acc: ChatStreamAccumulator,
    is_done: bool,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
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
    finalize_chat_turn(acc, ctx, event_tx, thinking_cb, replay_store).await
}

async fn process_chat_sse_frame(
    data: &str,
    acc: &mut ChatStreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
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
    ensure_chat_acknowledged(acc, ctx, event_tx).await?;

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
    let acc = read_chat_response_body(json_bytes, ctx, id_alloc, event_tx, thinking_cb).await?;
    finalize_chat_turn(acc, ctx, event_tx, thinking_cb, None).await
}

async fn read_chat_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    thinking_cb: Option<&ThinkingCallback>,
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
                .map(str::trim)
                .filter(|value| !value.is_empty())
            {
                acc.finish_reason_raw = Some(fr.to_owned());
            }
            if let Some(msg) = choice.get("message").or_else(|| choice.get("delta")) {
                ingest_chat_delta_or_message(&mut acc, msg, id_alloc, event_tx, thinking_cb)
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
    replay_store: Option<&dyn ReplayPayloadStore>,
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

    // A refused or filtered turn never proposes tool calls and returns no content or
    // replay attachments.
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

    // An errored, cancelled, or unrecognized termination never proposes or executes tool calls.
    if let Some(finish_reason) = aborted_chat_finish_reason(acc.finish_reason_raw.as_deref()) {
        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        if !acc.reasoning_buf.is_empty() {
            assistant_content.push(ContentBlock::Reasoning {
                text: acc.reasoning_buf,
                signature: None,
            });
        }
        if !acc.text_buf.is_empty() {
            assistant_content.push(ContentBlock::Text { text: acc.text_buf });
        }

        if has_usage {
            send_chat_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content,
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
    // The token limit can only cut off the last call. Without a finish reason, any call can lack
    // its arguments.
    let unconfirmed_calls = if acc.reply_end == ReplyEnd::OnlyDoneMarker {
        acc.tool_calls.len()
    } else {
        usize::from(matches!(
            acc.finish_reason_raw.as_deref(),
            Some("length" | "max_tokens")
        ))
    };
    for pending in acc.tool_calls.values().rev().take(unconfirmed_calls) {
        reject_cut_off_call(&pending.tool_name, &pending.arguments_buf)?;
    }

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
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
                ),
            })?;
        let provider_call_id = ProviderCallId::new(native_id_str).map_err(|error| {
            OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                logical_call_ids: vec![pending.logical_call_id],
                native_call_id: Some(scrub_error_label(native_id_str)),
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
                    scrub_error_label(&pending.tool_name),
                    pending.logical_call_id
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
        replay_store,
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
    let native_calls = tool_calls.values().map(|pending| NativeCall {
        logical_call_id: pending.logical_call_id,
        native_call_id: pending.raw_call_id.as_deref(),
        tool_name: &pending.tool_name,
    });
    check_native_call_ids(native_calls).map_err(|fault| match fault {
        NativeCallIdFault::MissingOrEmpty { call } => OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: None,
            detail: format!(
                "host-owned tool_call `{}` assigned {} has missing or empty native id; batch rejected before execution",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Invalid {
            call,
            native_call_id,
            error,
        } => OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: Some(scrub_error_label(native_call_id)),
            detail: format!(
                "host-owned tool_call `{}` assigned {} has invalid native id: {error}",
                scrub_error_label(call.tool_name),
                call.logical_call_id
            ),
        },
        NativeCallIdFault::Duplicate {
            native_call_id,
            logical_call_ids,
        } => {
            let native_id = scrub_error_label(native_call_id);
            let detail = format!(
                "duplicate native tool_call id `{native_id}` across {} host-owned tool calls ({logical_call_ids:?}); batch rejected before execution",
                logical_call_ids.len()
            );
            OpenAiError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::DuplicateCallId,
                logical_call_ids,
                native_call_id: Some(native_id),
                detail,
            }
        }
    })
}

fn build_chat_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    reasoning_text: &str,
    tool_calls: &[ToolCallSpec],
    replay_store: Option<&dyn ReplayPayloadStore>,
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
        let payload_ref = store_verified_payload(replay_store, bytes)?;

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

/// Non-normal Chat Completions termination reasons that must never propose or execute tool calls.
fn aborted_chat_finish_reason(raw_finish_reason: Option<&str>) -> Option<ProviderFinishReason> {
    match raw_finish_reason? {
        "stop" | "tool_calls" | "function_call" | "length" | "max_tokens" | "content_filter"
        | "refusal" => None,
        "cancelled" => Some(ProviderFinishReason::Cancelled),
        _ => Some(ProviderFinishReason::Error),
    }
}

fn determine_chat_finish_reason(
    has_tool_calls: bool,
    raw_finish_reason: Option<&str>,
    had_refusal: bool,
) -> ProviderFinishReason {
    if raw_finish_reason == Some("content_filter") {
        return ProviderFinishReason::ContentFilter;
    }
    if had_refusal || raw_finish_reason == Some("refusal") {
        return ProviderFinishReason::Refusal;
    }
    if let Some(aborted) = aborted_chat_finish_reason(raw_finish_reason) {
        return aborted;
    }
    if has_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match raw_finish_reason {
        Some("tool_calls" | "function_call") => ProviderFinishReason::ToolCalls,
        Some("length" | "max_tokens") => ProviderFinishReason::Length,
        Some("stop") | None => ProviderFinishReason::Stop,
        Some(_) => ProviderFinishReason::Error,
    }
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
