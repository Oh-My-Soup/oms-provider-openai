//! Entry points for SSE and JSON responses, and the events of a stream.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{ResponseBody, SseBodyError, read_sse_body};
use serde_json::Value;
use tokio::sync::mpsc;

use super::{
    ERROR_FORMAT, MAX_SSE_BODY_BYTES, ParseContext,
    finish::finalize_turn,
    output_items::{
        OutputItemState, ResponseIngestMode, StreamAccumulator, ingest_message_refusals,
        ingest_output_item, ingest_response_object, reasoning_item,
    },
    wire_index,
};
use crate::{
    config::LogicalCallIdAllocator,
    error::OpenAiError,
    replay::{ReplayPayloadStore, frame_item},
    retry::EventGate,
    stream_guard::StreamGuardConfig,
};

/// Read a successful response, as a stream when it is one, and store its replay payloads in
/// `replay_store`. Events are sent as the frames arrive through `event_gate`.
///
/// When `allow_continuation` is `false` (for example on stateless Codex turns or when the request
/// configured `store: false`), no [`oms_contracts::Continuation`] is minted or emitted even if the
/// server omits `"store": false` in the echoed response payload.
pub(crate) async fn parse_response(
    mut body: ResponseBody,
    ctx: &ParseContext,
    allow_continuation: bool,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    replay_store: &dyn ReplayPayloadStore,
    guard_config: StreamGuardConfig,
) -> Result<ProviderTurnResult, OpenAiError> {
    if !body.is_sse().await? {
        let json_bytes = body.read_to_end().await?;
        let acc = read_response_body(&json_bytes, ctx, id_alloc, event_gate, guard_config).await?;
        return finalize_turn(acc, ctx, allow_continuation, event_gate, Some(replay_store)).await;
    }

    let mut frames = body.into_frames();
    let mut acc = StreamAccumulator::with_guard(guard_config);
    let mut is_complete = false;
    while let Some(frame) = frames.next_frame().await? {
        if process_sse_frame(
            frame.event.as_deref(),
            &frame.data,
            &mut acc,
            ctx,
            id_alloc,
            event_gate,
        )
        .await?
        {
            is_complete = true;
            break;
        }
    }
    finalize_stream(
        acc,
        is_complete,
        ctx,
        allow_continuation,
        event_gate,
        Some(replay_store),
    )
    .await
}

/// Parse an `OpenAI` Responses Server-Sent Events (`text/event-stream`) byte payload,
/// emitting canonical [`ProviderEvent`]s onto `event_tx` and enforcing RFC-0001 B4
/// native `call_id` correlation invariants before emitting any `ToolCallProposed` or `Completed`.
pub async fn parse_responses_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_responses_stream_with_guard(
        sse_bytes,
        ctx,
        id_alloc,
        event_tx,
        StreamGuardConfig::default(),
    )
    .await
}

/// Parse an `OpenAI` Responses SSE byte payload with an explicit [`StreamGuardConfig`]
/// controlling [`oms_provider_support::StreamMarkupHealer`] and
/// [`oms_provider_support::ThinkingLoopDetector`].
pub async fn parse_responses_stream_with_guard(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    guard_config: StreamGuardConfig,
) -> Result<ProviderTurnResult, OpenAiError> {
    let mut event_gate = EventGate::passthrough(event_tx);
    let sse_error = |error: SseBodyError| OpenAiError::MalformedResponse(error.to_string());
    let mut acc = StreamAccumulator::with_guard(guard_config);
    let mut is_complete = false;
    for frame in read_sse_body(sse_bytes).map_err(sse_error)? {
        let frame = frame.map_err(sse_error)?;
        if process_sse_frame(
            frame.event.as_deref(),
            &frame.data,
            &mut acc,
            ctx,
            id_alloc,
            &mut event_gate,
        )
        .await?
        {
            is_complete = true;
            break;
        }
    }

    finalize_stream(acc, is_complete, ctx, true, &mut event_gate, None).await
}

async fn finalize_stream(
    acc: StreamAccumulator,
    is_complete: bool,
    ctx: &ParseContext,
    allow_continuation: bool,
    event_gate: &mut EventGate<'_>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ProviderTurnResult, OpenAiError> {
    if !acc.seen_any_event {
        return Err(OpenAiError::MalformedResponse(
            "SSE stream contained zero response events".to_owned(),
        ));
    }
    if !is_complete {
        return Err(OpenAiError::MalformedResponse(
            "SSE stream ended before `response.completed`, so the reply is incomplete".to_owned(),
        ));
    }
    finalize_turn(acc, ctx, allow_continuation, event_gate, replay_store).await
}

fn read_output_index(payload: &Value) -> Result<Option<usize>, OpenAiError> {
    payload
        .get("output_index")
        .and_then(Value::as_u64)
        .map(wire_index)
        .transpose()
}

/// Apply one frame. Returns `true` when the response is complete.
async fn process_sse_frame(
    sse_event_name: Option<&str>,
    data: &str,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
) -> Result<bool, OpenAiError> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        acc.lacks_final_response = true;
        return Ok(true);
    }

    let payload: Value = serde_json::from_str(trimmed).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid SSE JSON frame: {error}"))
    })?;
    acc.seen_any_event = true;

    let event_type = payload
        .get("type")
        .and_then(Value::as_str)
        .or(sse_event_name)
        .unwrap_or_default();

    match event_type {
        "response.created" | "response.in_progress" => {
            if let Some(id) = payload
                .pointer("/response/id")
                .and_then(Value::as_str)
                .filter(|value| !value.trim().is_empty())
            {
                acc.response_id = Some(id.to_owned());
            }
            if payload.pointer("/response/store").and_then(Value::as_bool) == Some(false) {
                acc.is_unstored = true;
            }
            ensure_acknowledged(acc, ctx, event_gate).await?;
        }

        "response.output_text.delta" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let raw_output_index = read_output_index(&payload)?;
            let item_id = payload
                .get("item_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty());
            if !delta.is_empty() || raw_output_index.is_some() || item_id.is_some() {
                let output_index =
                    acc.resolve_stream_index(raw_output_index, item_id, "message")?;
                acc.record_item_id(item_id, output_index);
                if acc
                    .active_text_index
                    .is_some_and(|prev| prev != output_index)
                {
                    flush_active_text(acc, event_gate).await?;
                }
                acc.active_text_index = Some(output_index);
                acc.items
                    .entry(output_index)
                    .or_insert_with(|| OutputItemState::Text {
                        text: String::new(),
                    });
                if !delta.is_empty() {
                    acc.streamed_text_indices.insert(output_index);
                    let healed = acc.stream_guard.push_text(delta)?;
                    if !healed.thinking_delta.is_empty() {
                        acc.healed_reasoning_buf.push_str(&healed.thinking_delta);
                        send_event(
                            event_gate,
                            ProviderEvent::ReasoningDelta {
                                delta: healed.thinking_delta,
                            },
                        )
                        .await?;
                    }
                    if !healed.text_delta.is_empty() {
                        if let Some(OutputItemState::Text { text }) =
                            acc.items.get_mut(&output_index)
                        {
                            text.push_str(&healed.text_delta);
                        }
                        send_event(
                            event_gate,
                            ProviderEvent::TextDelta {
                                delta: healed.text_delta,
                            },
                        )
                        .await?;
                    }
                }
            }
        }

        "response.output_text.done" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            if let Some(full_text) = payload.get("text").and_then(Value::as_str) {
                let raw_output_index = read_output_index(&payload)?;
                let item_id = payload
                    .get("item_id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|id| !id.is_empty());
                if !full_text.is_empty() || raw_output_index.is_some() || item_id.is_some() {
                    let output_index =
                        acc.resolve_stream_index(raw_output_index, item_id, "message")?;
                    acc.record_item_id(item_id, output_index);
                    if acc.active_text_index == Some(output_index) {
                        flush_active_text(acc, event_gate).await?;
                    }
                    if !acc.streamed_text_indices.contains(&output_index) && !full_text.is_empty() {
                        acc.streamed_text_indices.insert(output_index);
                        let healed = acc.stream_guard.heal_one_shot_text(full_text)?;
                        if !healed.thinking_delta.is_empty() {
                            acc.healed_reasoning_buf.push_str(&healed.thinking_delta);
                            send_event(
                                event_gate,
                                ProviderEvent::ReasoningDelta {
                                    delta: healed.thinking_delta,
                                },
                            )
                            .await?;
                        }
                        match acc.items.entry(output_index) {
                            std::collections::btree_map::Entry::Occupied(mut occ) => {
                                if let OutputItemState::Text { text } = occ.get_mut() {
                                    if text.is_empty() && !healed.text_delta.is_empty() {
                                        text.push_str(&healed.text_delta);
                                    }
                                }
                            }
                            std::collections::btree_map::Entry::Vacant(vac) => {
                                vac.insert(OutputItemState::Text {
                                    text: healed.text_delta,
                                });
                            }
                        }
                    }
                }
            }
        }

        "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            if !delta.is_empty() {
                acc.stream_guard.push_reasoning(delta)?;
                let item_id = payload.get("item_id").and_then(Value::as_str);
                let output_index =
                    acc.resolve_stream_index(read_output_index(&payload)?, item_id, "reasoning")?;
                acc.record_item_id(item_id, output_index);
                acc.streamed_reasoning_indices.insert(output_index);
                match acc.items.entry(output_index) {
                    std::collections::btree_map::Entry::Occupied(mut occ) => {
                        if let OutputItemState::Reasoning { text, .. } = occ.get_mut() {
                            text.push_str(delta);
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(vac) => {
                        vac.insert(OutputItemState::Reasoning {
                            text: delta.to_owned(),
                            signature: None,
                            signed_item: None,
                        });
                    }
                }
                send_event(
                    event_gate,
                    ProviderEvent::ReasoningDelta {
                        delta: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.refusal.delta" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if let Some(delta) = payload.get("delta").and_then(Value::as_str) {
                acc.refusal_buf.push_str(delta);
                acc.had_refusal = true;
            }
        }

        "response.refusal.done" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            let msg = payload
                .get("refusal")
                .and_then(Value::as_str)
                .map_or_else(|| std::mem::take(&mut acc.refusal_buf), ToOwned::to_owned);
            acc.had_refusal = true;
            acc.refusal_emitted = true;
            send_event(
                event_gate,
                ProviderEvent::RefusalDiagnostic {
                    message: msg,
                    provider_code: None,
                },
            )
            .await?;
        }

        "response.output_item.added" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            let item_id = payload.pointer("/item/id").and_then(Value::as_str);
            let output_index = acc.resolve_index(read_output_index(&payload)?, item_id)?;
            if let Some(item) = payload.get("item") {
                ingest_message_refusals(acc, item, event_gate).await?;
                if acc.is_isolated_or_aborted() {
                    return Ok(false);
                }
                ingest_output_item(acc, output_index, item, id_alloc, false, event_gate).await?;
            }
        }

        "response.function_call_arguments.delta" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let delta = payload.get("delta").and_then(Value::as_str).unwrap_or("");
            let output_index = read_output_index(&payload)?;
            let item_id = payload.get("item_id").and_then(Value::as_str);

            let call = acc.pending_call(output_index, item_id, id_alloc)?;
            call.arguments_buf.push_str(delta);
            let logical_call_id = call.logical_call_id;
            if !delta.is_empty() {
                send_event(
                    event_gate,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id,
                        delta_json: delta.to_owned(),
                    },
                )
                .await?;
            }
        }

        "response.function_call_arguments.done" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if acc.is_isolated_or_aborted() {
                return Ok(false);
            }
            let output_index = read_output_index(&payload)?;
            let item_id = payload.get("item_id").and_then(Value::as_str);
            let done_args = payload
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|args| !args.is_empty());
            let done_name = payload.get("name").and_then(Value::as_str);

            let call = acc.pending_call(output_index, item_id, id_alloc)?;
            if let Some(args) = done_args {
                call.final_arguments = Some(args.to_owned());
            }
            if let Some(name) = done_name {
                if call.tool_name.is_empty() {
                    name.clone_into(&mut call.tool_name);
                }
            }
        }

        "response.output_item.done" => {
            ensure_acknowledged(acc, ctx, event_gate).await?;
            if let Some(item) = payload.get("item") {
                ingest_message_refusals(acc, item, event_gate).await?;
                if acc.is_isolated_or_aborted() {
                    return Ok(false);
                }
                let item_id = item.get("id").and_then(Value::as_str);
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                let raw_output_index = read_output_index(&payload)?;
                let output_index = if matches!(item_type, "message" | "reasoning") {
                    acc.resolve_stream_index(raw_output_index, item_id, item_type)?
                } else {
                    acc.resolve_index(raw_output_index, item_id)?
                };
                if item_type == "message" && acc.active_text_index == Some(output_index) {
                    flush_active_text(acc, event_gate).await?;
                }
                if let Some(stored_index) =
                    ingest_output_item(acc, output_index, item, id_alloc, true, event_gate).await?
                {
                    acc.done_indices.insert(stored_index);
                    if let Some(item_json) = reasoning_item(item).and_then(|_| frame_item(trimmed))
                    {
                        acc.keep_signed_item(stored_index, item_json);
                    }
                }
            }
        }

        "response.completed" | "response.incomplete" | "response.cancelled" => {
            let response = payload.get("response").unwrap_or(&payload);
            let mode = match event_type {
                "response.incomplete" => ResponseIngestMode::StreamIncomplete,
                "response.cancelled" => ResponseIngestMode::StreamCancelled,
                _ => ResponseIngestMode::StreamCompleted,
            };
            ingest_response_object(acc, response, trimmed, ctx, id_alloc, event_gate, mode).await?;
            return Ok(true);
        }

        "response.failed" => {
            let err_obj = payload
                .pointer("/response/error")
                .or_else(|| payload.get("error"));
            let (code, message) = ERROR_FORMAT.read_error(err_obj, "OpenAI response failed");
            return Err(OpenAiError::ProviderResponseFailed { code, message });
        }

        "error" => {
            let err_obj = payload.get("error").unwrap_or(&payload);
            let (code, message) = ERROR_FORMAT.read_error(Some(err_obj), "OpenAI SSE error");
            return Err(OpenAiError::ProviderResponseFailed { code, message });
        }

        _ => {
            // Forward-compatible: ignore unknown informational lifecycle events cleanly.
        }
    }

    Ok(false)
}

/// Parse a non-streaming `OpenAI` Responses JSON body (`application/json`), emitting
/// canonical [`ProviderEvent`]s and applying identical B4 correlation enforcement.
pub async fn parse_responses_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, OpenAiError> {
    parse_responses_body_with_guard(
        json_bytes,
        ctx,
        id_alloc,
        event_tx,
        StreamGuardConfig::default(),
    )
    .await
}

/// Parse a non-streaming `OpenAI` Responses JSON body with an explicit [`StreamGuardConfig`].
pub async fn parse_responses_body_with_guard(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
    guard_config: StreamGuardConfig,
) -> Result<ProviderTurnResult, OpenAiError> {
    let mut event_gate = EventGate::passthrough(event_tx);
    let acc = read_response_body(json_bytes, ctx, id_alloc, &mut event_gate, guard_config).await?;
    finalize_turn(acc, ctx, true, &mut event_gate, None).await
}

async fn read_response_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    guard_config: StreamGuardConfig,
) -> Result<StreamAccumulator, OpenAiError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(OpenAiError::MalformedResponse(format!(
            "JSON response body length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        OpenAiError::MalformedResponse(format!("invalid JSON response body: {error}"))
    })?;

    if !payload.is_object() {
        return Err(OpenAiError::MalformedResponse(
            "expected top-level JSON object for OpenAI Responses body".to_owned(),
        ));
    }

    // Top-level error envelope.
    if payload.get("error").is_some_and(|value| !value.is_null()) && payload.get("output").is_none()
    {
        let (code, message) = ERROR_FORMAT.read_error(payload.get("error"), "OpenAI API error");
        return Err(OpenAiError::ProviderResponseFailed { code, message });
    }

    let mut acc = StreamAccumulator::for_response_body(guard_config);

    let json = std::str::from_utf8(json_bytes).unwrap_or_default();
    ingest_response_object(
        &mut acc,
        &payload,
        json,
        ctx,
        id_alloc,
        event_gate,
        ResponseIngestMode::Body,
    )
    .await?;
    Ok(acc)
}

/// Flush any held-back bytes in the active text item's [`oms_provider_support::StreamMarkupHealer`].
pub(super) async fn flush_active_text(
    acc: &mut StreamAccumulator,
    event_gate: &mut EventGate<'_>,
) -> Result<(), OpenAiError> {
    let Some(output_index) = acc.active_text_index.take() else {
        return Ok(());
    };
    let flushed = acc.stream_guard.flush_text()?;
    if !flushed.thinking_delta.is_empty() {
        acc.healed_reasoning_buf.push_str(&flushed.thinking_delta);
        send_event(
            event_gate,
            ProviderEvent::ReasoningDelta {
                delta: flushed.thinking_delta,
            },
        )
        .await?;
    }
    if !flushed.text_delta.is_empty() {
        match acc.items.entry(output_index) {
            std::collections::btree_map::Entry::Occupied(mut occ) => {
                if let OutputItemState::Text { text } = occ.get_mut() {
                    text.push_str(&flushed.text_delta);
                }
            }
            std::collections::btree_map::Entry::Vacant(vac) => {
                vac.insert(OutputItemState::Text {
                    text: flushed.text_delta.clone(),
                });
            }
        }
        send_event(
            event_gate,
            ProviderEvent::TextDelta {
                delta: flushed.text_delta,
            },
        )
        .await?;
    }
    Ok(())
}

pub(super) async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    event_gate: &mut EventGate<'_>,
) -> Result<(), OpenAiError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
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

pub(super) async fn send_event(
    event_gate: &mut EventGate<'_>,
    event: ProviderEvent,
) -> Result<(), OpenAiError> {
    event_gate.send(event).await.map_err(OpenAiError::from)
}
