//! End of a Chat Completions turn: refusal isolation, B4 validation, tool calls, replay
//! attachments and finish reason.

use std::collections::BTreeMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, ModuleId, PROVIDER_ATTACHMENT_VERSION,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderTurnResult, ReplayAttachment,
    ReplayMode, ToolCallSpec, TurnId,
};
use oms_provider_support::{
    NativeCall, NativeCallIdFault, ThinkingCallback, check_native_call_ids, scrub_error_label,
    store_verified_payload,
};
use serde::{Deserialize, Serialize};

use super::{
    ChatStreamAccumulator, PendingChatToolCall, ReplyEnd, emit_healed_chat_text,
    emit_thinking_delta, record_checked_thinking_delta, send_chat_event,
};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{MalformedCorrelationKind, OpenAiError},
    parse::{OpenAiCallCorrelation, ParseContext, reject_cut_off_call},
    replay::ReplayPayloadStore,
    retry::EventGate,
};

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

pub(super) async fn finalize_chat_turn(
    mut acc: ChatStreamAccumulator,
    ctx: &ParseContext,
    event_gate: &mut EventGate<'_>,
    thinking_cb: Option<&ThinkingCallback>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ProviderTurnResult, OpenAiError> {
    // Flush any trailing bytes held in `<think>` tag lookahead buffer.
    let flushed = acc.think_splitter.finish();
    if !flushed.thinking_delta.is_empty() {
        emit_thinking_delta(&mut acc, &flushed.thinking_delta, event_gate, thinking_cb).await?;
    }
    if !flushed.text_delta.is_empty() {
        emit_healed_chat_text(&mut acc, &flushed.text_delta, event_gate, thinking_cb).await?;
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
            event_gate,
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code,
            },
        )
        .await?;

        if has_usage {
            send_chat_event(event_gate, ProviderEvent::UsageUpdate(usage)).await?;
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
        send_chat_event(event_gate, ProviderEvent::Completed(result.clone())).await?;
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
            send_chat_event(event_gate, ProviderEvent::UsageUpdate(usage)).await?;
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
        send_chat_event(event_gate, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    // Flush any held-back bytes in StreamMarkupHealer and run final EOF thinking-loop scan
    // strictly on normal (non-refused, non-aborted) completions.
    let healer_tail = acc.stream_guard.flush_text()?;
    if !healer_tail.thinking_delta.is_empty() {
        record_checked_thinking_delta(
            &mut acc,
            &healer_tail.thinking_delta,
            event_gate,
            thinking_cb,
        )
        .await?;
    }
    if !healer_tail.text_delta.is_empty() {
        acc.text_buf.push_str(&healer_tail.text_delta);
        send_chat_event(
            event_gate,
            ProviderEvent::TextDelta {
                delta: healer_tail.text_delta,
            },
        )
        .await?;
    }
    acc.stream_guard.finish_reasoning()?;
    acc.stream_guard.check_visible_text(&acc.text_buf)?;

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

        let arguments_json = acc.stream_guard.parse_and_heal_tool_arguments(
            &pending.arguments_buf,
            &pending.tool_name,
            pending.logical_call_id,
        )?;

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
        send_chat_event(event_gate, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_chat_event(event_gate, ProviderEvent::UsageUpdate(usage)).await?;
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
            event_gate,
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

    send_chat_event(event_gate, ProviderEvent::Completed(result.clone())).await?;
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
