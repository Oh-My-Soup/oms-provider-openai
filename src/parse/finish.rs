//! End of a turn: refusal isolation, B4 validation, tool calls, replay attachments and continuation.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, Continuation, ExecutionOwner, ModuleId, PROVIDER_ATTACHMENT_VERSION,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderItemId, ProviderTurnResult,
    ReplayAttachment, ReplayMode, ToolCallSpec,
};
use oms_provider_support::{
    NativeCall, NativeCallIdFault, check_native_call_ids, scrub_error_label, store_verified_payload,
};
use serde::de::IgnoredAny;

use super::{
    OpenAiCallCorrelation, OpenAiReplayPayload, ParseContext,
    output_items::{OutputItemState, StreamAccumulator},
    stream::{flush_active_text, send_event},
};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{MalformedCorrelationKind, OpenAiError},
    replay::{ReplayPayloadStore, SignedReasoningPayload},
    retry::EventGate,
};

pub(super) async fn finalize_turn(
    mut acc: StreamAccumulator,
    ctx: &ParseContext,
    allow_continuation: bool,
    event_gate: &mut EventGate<'_>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ProviderTurnResult, OpenAiError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();
    let response_end = classify_response_end(
        acc.status.as_deref(),
        acc.incomplete_reason.as_deref(),
        acc.had_refusal,
    );

    // A refused or filtered turn never proposes tool calls and returns no content,
    // replay attachments or continuation.
    let is_content_filter = response_end == ResponseEnd::ContentFilter;

    if matches!(
        response_end,
        ResponseEnd::ContentFilter | ResponseEnd::Refusal
    ) {
        if !acc.refusal_emitted {
            acc.refusal_emitted = true;
            let buffered = std::mem::take(&mut acc.refusal_buf);
            let (provider_code, message) = if is_content_filter {
                let msg = if buffered.trim().is_empty() {
                    "OpenAI Responses turn isolated due to content_filter".to_owned()
                } else {
                    buffered
                };
                (Some("content_filter".to_owned()), msg)
            } else {
                let msg = if buffered.trim().is_empty() {
                    "OpenAI Responses turn ended with refusal".to_owned()
                } else {
                    buffered
                };
                (Some("refusal".to_owned()), msg)
            };
            send_event(
                event_gate,
                ProviderEvent::RefusalDiagnostic {
                    message,
                    provider_code,
                },
            )
            .await?;
        }

        if has_usage {
            send_event(event_gate, ProviderEvent::UsageUpdate(usage)).await?;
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
        send_event(event_gate, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    // A cancelled turn never proposes tool calls, produces replay attachments, or establishes a
    // continuation. Unexpected and non-terminal endings fail closed instead of becoming
    // successful turns with an Error finish reason.
    let normal_end = match response_end {
        ResponseEnd::Cancelled => {
            let mut assistant_content: Vec<ContentBlock> = Vec::new();
            for item_state in acc.items.into_values() {
                match item_state {
                    OutputItemState::Text { text } if !text.is_empty() => {
                        assistant_content.push(ContentBlock::Text { text });
                    }
                    OutputItemState::Reasoning {
                        text, signature, ..
                    } if !text.is_empty() || signature.is_some() => {
                        assistant_content.push(ContentBlock::Reasoning { text, signature });
                    }
                    OutputItemState::Text { .. }
                    | OutputItemState::Reasoning { .. }
                    | OutputItemState::FunctionCall(_)
                    | OutputItemState::ProviderCall { .. } => {}
                }
            }

            if has_usage {
                send_event(event_gate, ProviderEvent::UsageUpdate(usage)).await?;
            }

            let result = ProviderTurnResult {
                response_id: acc.response_id,
                assistant_content,
                tool_calls: Vec::new(),
                finish_reason: ProviderFinishReason::Cancelled,
                usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            send_event(event_gate, ProviderEvent::Completed(result.clone())).await?;
            return Ok(result);
        }
        ResponseEnd::UnexpectedStatus(status) => {
            return Err(OpenAiError::MalformedResponse(format!(
                "OpenAI Responses response ended with non-terminal or unexpected status `{}`",
                scrub_error_label(status)
            )));
        }
        ResponseEnd::UnexpectedReason(reason) => {
            return Err(OpenAiError::MalformedResponse(format!(
                "OpenAI Responses response ended with unexpected incomplete reason `{}`",
                scrub_error_label(reason)
            )));
        }
        ResponseEnd::Complete => NormalEnd::Complete,
        ResponseEnd::LimitReached => NormalEnd::LimitReached,
        ResponseEnd::ContentFilter | ResponseEnd::Refusal => {
            return Err(OpenAiError::MalformedResponse(
                "isolated Responses ending reached normal finalization".to_owned(),
            ));
        }
    };

    // Flush any trailing bytes held in StreamMarkupHealer and run final EOF thinking-loop scan
    // strictly on normal (non-refused, non-cancelled) completions.
    flush_active_text(&mut acc, event_gate).await?;
    acc.stream_guard.finish_reasoning()?;

    // ------------------------------------------------------------------------
    // RFC-0001 B4 / Scenario 2: Validate native `call_id` correlation across
    // the ENTIRE host-owned batch BEFORE emitting ANY `ToolCallProposed` or
    // `Completed` event. Never fabricate synthetic native call IDs!
    // ------------------------------------------------------------------------
    validate_host_call_batch(&acc.items)?;
    // The token limit can only cut off the last item. Without the final response, any call can
    // lack its arguments.
    let unconfirmed_items = if acc.lacks_final_response {
        acc.items.len()
    } else {
        usize::from(normal_end == NormalEnd::LimitReached)
    };
    for item in acc.items.values().rev().take(unconfirmed_items) {
        if let OutputItemState::FunctionCall(fc) = item {
            reject_cut_off_call(&fc.tool_name, fc.arguments())?;
        }
    }

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    if !acc.healed_reasoning_buf.is_empty() {
        assistant_content.push(ContentBlock::Reasoning {
            text: acc.healed_reasoning_buf,
            signature: None,
        });
    }
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut signed_items: Vec<String> = Vec::new();
    let mut has_host_tool_calls = false;

    for (_output_index, item_state) in acc.items {
        match item_state {
            OutputItemState::Text { text } => {
                if !text.is_empty() {
                    acc.stream_guard.check_visible_text(&text)?;
                    assistant_content.push(ContentBlock::Text { text });
                }
            }
            OutputItemState::Reasoning {
                text,
                signature,
                signed_item,
            } => {
                signed_items.extend(signed_item);
                if !text.is_empty() || signature.is_some() {
                    assistant_content.push(ContentBlock::Reasoning { text, signature });
                }
            }
            OutputItemState::FunctionCall(fc) => {
                let native_call_id_str = fc
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                    .ok_or_else(|| OpenAiError::MalformedNativeCorrelation {
                        kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                        logical_call_ids: vec![fc.logical_call_id],
                        native_call_id: None,
                        detail: format!(
                            "host function call `{}` ({}) missing native call_id",
                            scrub_error_label(&fc.tool_name),
                            fc.logical_call_id
                        ),
                    })?;
                let provider_call_id =
                    ProviderCallId::new(native_call_id_str).map_err(|error| {
                        OpenAiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
                            logical_call_ids: vec![fc.logical_call_id],
                            native_call_id: Some(scrub_error_label(native_call_id_str)),
                            detail: format!("invalid native call_id: {error}"),
                        }
                    })?;

                let provider_item_id = match fc
                    .raw_item_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                {
                    Some(raw) => Some(ProviderItemId::new(raw)?),
                    None => None,
                };

                let raw_args = fc.arguments();
                let arguments_json = acc.stream_guard.parse_and_heal_tool_arguments(
                    raw_args,
                    &fc.tool_name,
                    fc.logical_call_id,
                )?;

                if fc.tool_name.trim().is_empty() {
                    return Err(OpenAiError::MalformedResponse(format!(
                        "function call ({}) missing tool name",
                        fc.logical_call_id
                    )));
                }

                let spec = ToolCallSpec {
                    logical_call_id: fc.logical_call_id,
                    provider_call_id: Some(provider_call_id),
                    provider_item_id,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: fc.tool_name,
                    arguments_json,
                };
                has_host_tool_calls = true;
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }
            OutputItemState::ProviderCall {
                logical_call_id,
                provider_item_id,
                tool_name,
                arguments_json,
            } => {
                let item_id = match provider_item_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty())
                {
                    Some(raw) => Some(ProviderItemId::new(raw)?),
                    None => None,
                };
                let spec = ToolCallSpec {
                    logical_call_id,
                    provider_call_id: None,
                    provider_item_id: item_id,
                    execution_owner: ExecutionOwner::Provider,
                    tool_name,
                    arguments_json,
                };
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
            }
        }
    }

    // Batch passed B4 validation cleanly: emit canonical ToolCallProposed events in order.
    for spec in &tool_calls {
        send_event(event_gate, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(event_gate, ProviderEvent::UsageUpdate(usage)).await?;
    }

    // Build durable ReplayAttachment(s) with full ReplayCompatibilityKey.
    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        &tool_calls,
        signed_items,
        replay_store,
    )?;
    for att in &replay_attachments {
        send_event(
            event_gate,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
    }

    // Build ephemeral Continuation handle when continuations are permitted and the server stored
    // the response.
    let stored_response_id = acc
        .response_id
        .as_ref()
        .filter(|_| allow_continuation && !acc.is_unstored);
    let continuation = stored_response_id.map(|resp_id| Continuation {
        connection_epoch: ctx.connection_epoch,
        remote_conversation_id: None,
        previous_response_id: Some(resp_id.clone()),
        acknowledged_input: ctx.covered_entries.clone(),
        projection_digest: ctx.base_projection_digest.clone(),
        delivered_injection_ids: Some(ctx.delivered_injection_ids.clone()),
        expires_at_unix_ms: ctx
            .continuation_ttl_ms
            .map(|ttl| ctx.now_unix_ms.saturating_add(ttl)),
    });
    if let Some(ref cont) = continuation {
        send_event(event_gate, ProviderEvent::ContinuationUpdated(cont.clone())).await?;
    }

    let finish_reason = determine_finish_reason(has_host_tool_calls, normal_end);

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation,
    };

    send_event(event_gate, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
}

/// Refuse a reply that ended inside the arguments of a call, so that the call never runs with a
/// part of them.
///
/// Arguments are a JSON object, so a part of them is empty or not valid JSON.
pub(crate) fn reject_cut_off_call(tool_name: &str, arguments: &str) -> Result<(), OpenAiError> {
    if serde_json::from_str::<IgnoredAny>(arguments).is_ok() {
        return Ok(());
    }
    Err(OpenAiError::MalformedResponse(format!(
        "the reply ended inside the arguments of tool call `{}`, so no call was run",
        scrub_error_label(tool_name)
    )))
}

/// Strictly enforce RFC-0001 B4 / Scenario 2 on all host-owned function calls in the batch.
fn validate_host_call_batch(items: &BTreeMap<usize, OutputItemState>) -> Result<(), OpenAiError> {
    let native_calls = items.values().filter_map(|item| match item {
        OutputItemState::FunctionCall(fc) => Some(NativeCall {
            logical_call_id: fc.logical_call_id,
            native_call_id: fc.raw_call_id.as_deref(),
            tool_name: &fc.tool_name,
        }),
        _ => None,
    });
    check_native_call_ids(native_calls).map_err(|fault| match fault {
        NativeCallIdFault::MissingOrEmpty { call } => OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![call.logical_call_id],
            native_call_id: None,
            detail: format!(
                "host-owned function_call `{}` assigned {} has missing or empty native call_id; batch rejected before execution",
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
                "host-owned function_call `{}` assigned {} has invalid native call_id: {error}",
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
                "duplicate native call_id `{native_id}` across {} host-owned function calls ({logical_call_ids:?}); batch rejected before execution",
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

/// Build deterministic durable [`ReplayAttachment`]s carrying the full
/// [`oms_contracts::ReplayCompatibilityKey`], and put their payloads in `replay_store`:
/// `AppendDelta` and, when there are any, `CorrelationMetadata` for the tool calls and
/// `SignedBlock` for the encrypted reasoning items.
pub fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    tool_calls: &[ToolCallSpec],
    signed_items: Vec<String>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<Vec<ReplayAttachment>, OpenAiError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));
    let attachment =
        |scope: &str, payload: Vec<u8>, replay_mode| -> Result<ReplayAttachment, OpenAiError> {
            Ok(ReplayAttachment {
                owner: owner.clone(),
                format_version: format_version.clone(),
                scope: format!("turn:{}:{scope}", ctx.turn_id.as_u64()),
                covered_entries: ctx.covered_entries.clone(),
                base_projection_digest: ctx.base_projection_digest.clone(),
                compatibility_key: ctx.compatibility_key.clone(),
                payload_ref: store_verified_payload(replay_store, payload)?,
                replay_mode,
            })
        };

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

    let mut attachments = Vec::new();

    if response_id.is_some() {
        let delta_payload = OpenAiReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            correlations: Vec::new(),
        };
        let bytes = serde_json::to_vec(&delta_payload)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        attachments.push(attachment("append_delta", bytes, ReplayMode::AppendDelta)?);
    }

    if !correlations.is_empty() {
        let corr_payload = OpenAiReplayPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            encoding_rev: ctx.compatibility_key.encoding_rev.clone(),
            correlations,
        };
        let bytes = serde_json::to_vec(&corr_payload)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        attachments.push(attachment(
            "correlation_metadata",
            bytes,
            ReplayMode::CorrelationMetadata,
        )?);
    }

    if !signed_items.is_empty() {
        let signed_payload = SignedReasoningPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            items: signed_items,
        };
        let bytes = serde_json::to_vec(&signed_payload)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        attachments.push(attachment(
            "signed_reasoning",
            bytes,
            ReplayMode::SignedBlock,
        )?);
    }

    Ok(attachments)
}

/// Normalized terminal disposition derived once from `response.status`,
/// `response.incomplete_details.reason`, and refusal flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseEnd<'a> {
    Complete,
    LimitReached,
    ContentFilter,
    Refusal,
    Cancelled,
    UnexpectedStatus(&'a str),
    UnexpectedReason(&'a str),
}

/// Normal turn endings after refusal, cancellation, and unexpected-status errors are handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NormalEnd {
    Complete,
    LimitReached,
}

pub(super) fn classify_response_end<'a>(
    status: Option<&'a str>,
    incomplete_reason: Option<&'a str>,
    had_refusal: bool,
) -> ResponseEnd<'a> {
    if status == Some("content_filter") || incomplete_reason == Some("content_filter") {
        return ResponseEnd::ContentFilter;
    }
    if had_refusal {
        return ResponseEnd::Refusal;
    }
    if status == Some("cancelled") || incomplete_reason == Some("cancelled") {
        return ResponseEnd::Cancelled;
    }
    match status {
        Some("completed") | None => match incomplete_reason {
            None => ResponseEnd::Complete,
            Some("max_output_tokens" | "max_messages" | "reasoning_deadline_exceeded") => {
                ResponseEnd::LimitReached
            }
            Some(reason) => ResponseEnd::UnexpectedReason(reason),
        },
        Some("incomplete") => match incomplete_reason {
            None | Some("max_output_tokens" | "max_messages" | "reasoning_deadline_exceeded") => {
                ResponseEnd::LimitReached
            }
            Some(reason) => ResponseEnd::UnexpectedReason(reason),
        },
        Some(other) => ResponseEnd::UnexpectedStatus(other),
    }
}

/// Whether terminal response ingestion must suppress output items and stream-guard flushing.
pub(super) fn response_end_suppresses_ingestion(
    status: Option<&str>,
    incomplete_reason: Option<&str>,
    had_refusal: bool,
) -> bool {
    matches!(
        classify_response_end(status, incomplete_reason, had_refusal),
        ResponseEnd::ContentFilter
            | ResponseEnd::Refusal
            | ResponseEnd::Cancelled
            | ResponseEnd::UnexpectedStatus(_)
            | ResponseEnd::UnexpectedReason(_)
    )
}

const fn determine_finish_reason(
    has_host_tool_calls: bool,
    normal_end: NormalEnd,
) -> ProviderFinishReason {
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match normal_end {
        NormalEnd::Complete => ProviderFinishReason::Stop,
        NormalEnd::LimitReached => ProviderFinishReason::Length,
    }
}
