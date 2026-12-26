//! Output items of a response: the state collected from stream events and from the complete
//! response object.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use oms_contracts::{LogicalCallId, ProviderEvent, TokenUsage};
use oms_provider_support::scrub_error_label;
use serde_json::Value;

use super::{
    ERROR_FORMAT, ParseContext,
    finish::response_end_suppresses_ingestion,
    index_after,
    stream::{ensure_acknowledged, flush_active_text, send_event},
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{MalformedCorrelationKind, OpenAiError},
    replay::{encrypted_content, response_output_items},
    retry::EventGate,
    stream_guard::{StreamGuard, StreamGuardConfig},
};

#[derive(Debug, Clone)]
pub(super) enum OutputItemState {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
        signature: Option<String>,
        /// Exact JSON text of the complete item, when it has encrypted content.
        signed_item: Option<String>,
    },
    FunctionCall(PendingFunctionCall),
    ProviderCall {
        logical_call_id: LogicalCallId,
        provider_item_id: Option<String>,
        tool_name: String,
        arguments_json: Value,
    },
}

impl OutputItemState {
    fn matches_type(&self, item_type: &str) -> bool {
        match self {
            Self::Text { .. } => item_type == "message",
            Self::Reasoning { .. } => item_type == "reasoning",
            Self::FunctionCall(_) => item_type == "function_call",
            Self::ProviderCall { tool_name, .. } => tool_name == item_type,
        }
    }
}

fn is_supported_output_item_type(item_type: &str) -> bool {
    matches!(
        item_type,
        "function_call"
            | "message"
            | "reasoning"
            | "web_search_call"
            | "file_search_call"
            | "code_interpreter_call"
            | "computer_call"
            | "image_generation_call"
    )
}

fn normalize_item_id(item_id: Option<&str>) -> Option<&str> {
    item_id.map(str::trim).filter(|id| !id.is_empty())
}

#[derive(Debug, Clone)]
pub(super) struct PendingFunctionCall {
    pub(super) logical_call_id: LogicalCallId,
    pub(super) raw_call_id: Option<String>,
    pub(super) raw_item_id: Option<String>,
    pub(super) tool_name: String,
    pub(super) arguments_buf: String,
    pub(super) final_arguments: Option<String>,
}

impl PendingFunctionCall {
    /// JSON text of the arguments: the complete ones, or else the parts that arrived.
    pub(super) fn arguments(&self) -> &str {
        self.final_arguments
            .as_deref()
            .unwrap_or(&self.arguments_buf)
            .trim()
    }
}

#[derive(Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent stream progress flags, not states of one machine"
)]
pub(super) struct StreamAccumulator {
    pub(super) acknowledged: bool,
    pub(super) response_id: Option<String>,
    pub(super) status: Option<String>,
    pub(super) incomplete_reason: Option<String>,
    pub(super) usage: Option<TokenUsage>,
    pub(super) items: BTreeMap<usize, OutputItemState>,
    item_id_to_index: HashMap<String, usize>,
    pub(super) done_indices: BTreeSet<usize>,
    identified_indices: BTreeSet<usize>,
    pub(super) refusal_buf: String,
    pub(super) had_refusal: bool,
    pub(super) refusal_emitted: bool,
    pub(super) seen_any_event: bool,
    /// The stream ended with `[DONE]`, without an event that has the complete response.
    pub(super) lacks_final_response: bool,
    /// The server did not store the response, so no request can continue it.
    pub(super) is_unstored: bool,
    /// Streaming markup healer and thinking-loop detector guard.
    pub(super) stream_guard: StreamGuard,
    /// Active text output item currently owning the streaming healer holdback buffer.
    pub(super) active_text_index: Option<usize>,
    /// Output item indices whose text has already been processed through [`StreamGuard`].
    pub(super) streamed_text_indices: HashSet<usize>,
    /// Output item indices whose reasoning has already been checked by [`ThinkingLoopDetector`].
    pub(super) streamed_reasoning_indices: HashSet<usize>,
    /// Reasoning text healed out of leaked markup inside visible text deltas.
    pub(super) healed_reasoning_buf: String,
}

impl StreamAccumulator {
    pub(super) fn with_guard(guard_config: StreamGuardConfig) -> Self {
        Self {
            stream_guard: StreamGuard::new(guard_config),
            ..Self::default()
        }
    }

    pub(super) fn for_response_body(guard_config: StreamGuardConfig) -> Self {
        Self {
            seen_any_event: true,
            stream_guard: StreamGuard::new(guard_config),
            ..Self::default()
        }
    }

    fn next_free_index(&self) -> Result<usize, OpenAiError> {
        index_after(&self.items)
    }

    pub(super) fn record_item_id(&mut self, item_id: Option<&str>, index: usize) {
        if let Some(id) = normalize_item_id(item_id) {
            self.item_id_to_index.insert(id.to_owned(), index);
            self.identified_indices.insert(index);
        }
    }

    fn index_has_id(&self, index: usize) -> bool {
        self.identified_indices.contains(&index)
    }

    fn last_open_index_of_type(&self, item_type: &str) -> Option<usize> {
        self.items.iter().rev().find_map(|(&idx, state)| {
            (!self.done_indices.contains(&idx) && state.matches_type(item_type)).then_some(idx)
        })
    }

    /// Index of the item that an event names, or the next free one for an unknown item.
    pub(super) fn resolve_index(
        &self,
        output_index: Option<usize>,
        item_id: Option<&str>,
    ) -> Result<usize, OpenAiError> {
        output_index
            .or_else(|| {
                let id = normalize_item_id(item_id)?;
                self.item_id_to_index.get(id).copied()
            })
            .map_or_else(|| self.next_free_index(), Ok)
    }

    /// Index for a text or reasoning stream event: honors a matching explicit `output_index`,
    /// otherwise resolves by `item_id`, falls back to the last open item of the same kind,
    /// and allocates a fresh index only when no matching item exists.
    pub(super) fn resolve_stream_index(
        &self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        item_type: &str,
    ) -> Result<usize, OpenAiError> {
        let matches_at = |idx: usize| {
            self.items
                .get(&idx)
                .is_none_or(|state| state.matches_type(item_type))
        };

        if let Some(idx) = output_index {
            if matches_at(idx) {
                return Ok(idx);
            }
        }

        if let Some(id) = normalize_item_id(item_id) {
            if let Some(&idx) = self.item_id_to_index.get(id) {
                if matches_at(idx) {
                    return Ok(idx);
                }
            }
            if let Some(idx) = self
                .last_open_index_of_type(item_type)
                .filter(|&idx| !self.index_has_id(idx))
            {
                return Ok(idx);
            }
            return self.next_free_index();
        }

        if let Some(idx) = self.last_open_index_of_type(item_type) {
            return Ok(idx);
        }

        self.next_free_index()
    }

    /// Text of the reasoning item that a reasoning event names. A new item starts empty.
    pub(super) fn reasoning_text(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
    ) -> Result<Option<&mut String>, OpenAiError> {
        let index = self.resolve_stream_index(output_index, item_id, "reasoning")?;
        self.record_item_id(item_id, index);
        self.streamed_reasoning_indices.insert(index);
        let item = self
            .items
            .entry(index)
            .or_insert_with(|| OutputItemState::Reasoning {
                text: String::new(),
                signature: None,
                signed_item: None,
            });
        Ok(match item {
            OutputItemState::Reasoning { text, .. } => Some(text),
            _ => None,
        })
    }

    /// Avoid overwriting or silently discarding an item when an explicit index is already
    /// occupied by a different item kind.
    fn resolve_ingest_index(
        &self,
        output_index: usize,
        item_id: Option<&str>,
        item_type: &str,
    ) -> Result<usize, OpenAiError> {
        let matches_at = |idx: usize| {
            self.items
                .get(&idx)
                .is_none_or(|state| state.matches_type(item_type))
        };
        if matches_at(output_index) {
            return Ok(output_index);
        }
        if let Some(id) = normalize_item_id(item_id) {
            if let Some(&known_idx) = self.item_id_to_index.get(id) {
                if matches_at(known_idx) {
                    return Ok(known_idx);
                }
            }
        }
        self.next_free_index()
    }

    /// The call that an argument event names. Its arguments can arrive before the event that
    /// announces it, so an unknown call is created here.
    pub(super) fn pending_call(
        &mut self,
        output_index: Option<usize>,
        item_id: Option<&str>,
        id_alloc: &LogicalCallIdAllocator,
    ) -> Result<&mut PendingFunctionCall, OpenAiError> {
        let idx = match output_index {
            Some(idx)
                if self
                    .items
                    .get(&idx)
                    .is_none_or(|state| state.matches_type("function_call")) =>
            {
                idx
            }
            Some(idx) => normalize_item_id(item_id)
                .and_then(|id| self.item_id_to_index.get(id).copied())
                .filter(|&known| {
                    self.items
                        .get(&known)
                        .is_some_and(|state| state.matches_type("function_call"))
                })
                .unwrap_or(idx),
            None => self.resolve_index(None, item_id)?,
        };
        let item = match self.items.entry(idx) {
            std::collections::btree_map::Entry::Occupied(occ) => occ.into_mut(),
            std::collections::btree_map::Entry::Vacant(vac) => {
                let logical_call_id = id_alloc.allocate()?;
                if let Some(id) = normalize_item_id(item_id) {
                    self.item_id_to_index.insert(id.to_owned(), idx);
                    self.identified_indices.insert(idx);
                }
                vac.insert(OutputItemState::FunctionCall(PendingFunctionCall {
                    logical_call_id,
                    raw_call_id: None,
                    raw_item_id: item_id.map(ToOwned::to_owned),
                    tool_name: String::new(),
                    arguments_buf: String::new(),
                    final_arguments: None,
                }))
            }
        };
        let OutputItemState::FunctionCall(call) = item else {
            return Err(OpenAiError::MalformedResponse(format!(
                "function call arguments arrived for output item {idx}, which is not a function call"
            )));
        };
        Ok(call)
    }

    /// Keep the exact text of a complete reasoning item with encrypted content.
    ///
    /// Its content replaces the one from an earlier event, which can be incomplete.
    pub(super) fn keep_signed_item(&mut self, output_index: usize, item_json: &str) {
        if let Some(OutputItemState::Reasoning {
            signature,
            signed_item,
            ..
        }) = self.items.get_mut(&output_index)
        {
            if let Some(content) = encrypted_content(item_json) {
                *signature = Some(content);
                *signed_item = Some(item_json.to_owned());
            }
        }
    }

    pub(super) fn is_isolated_or_aborted(&self) -> bool {
        response_end_suppresses_ingestion(
            self.status.as_deref(),
            self.incomplete_reason.as_deref(),
            self.had_refusal,
        )
    }
}

/// Mode controlling how [`ingest_response_object`] applies terminal event status and emits
/// unstreamed text deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseIngestMode {
    /// Non-streaming JSON response body (emit `TextDelta` for finalized unstreamed message items).
    Body,
    /// `response.completed` SSE frame.
    StreamCompleted,
    /// `response.incomplete` SSE frame (defaults blank/missing status to `"incomplete"`).
    StreamIncomplete,
    /// `response.cancelled` SSE frame (forces status to `"cancelled"` unless response failed).
    StreamCancelled,
}

/// Record any `refusal` parts inside a `message` item and emit a single `RefusalDiagnostic`.
pub(super) async fn ingest_message_refusals(
    acc: &mut StreamAccumulator,
    item: &Value,
    event_gate: &mut EventGate<'_>,
) -> Result<(), OpenAiError> {
    if item.get("type").and_then(Value::as_str) != Some("message") {
        return Ok(());
    }
    let Some(content_arr) = item.get("content").and_then(Value::as_array) else {
        return Ok(());
    };
    for part in content_arr {
        if part.get("type").and_then(Value::as_str) == Some("refusal") {
            let refusal_msg = part
                .get("refusal")
                .or_else(|| part.get("text"))
                .and_then(Value::as_str)
                .unwrap_or("model refused request")
                .to_owned();
            acc.had_refusal = true;
            if !acc.refusal_emitted {
                acc.refusal_emitted = true;
                send_event(
                    event_gate,
                    ProviderEvent::RefusalDiagnostic {
                        message: refusal_msg,
                        provider_code: None,
                    },
                )
                .await?;
            }
        }
    }
    Ok(())
}

/// The item itself when it is a reasoning item.
pub(super) fn reasoning_item(item: &Value) -> Option<&Value> {
    (item.get("type").and_then(Value::as_str) == Some("reasoning")).then_some(item)
}

/// Read terminal metadata that compatible servers may omit. Missing, null, and blank values are
/// absent; any other type fails closed because the response may not be terminal.
fn read_end_field<'a>(
    response: &'a Value,
    field_name: &str,
) -> Result<Option<&'a str>, OpenAiError> {
    match response.get(field_name) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.trim()).filter(|value| !value.is_empty())),
        Some(_) => Err(OpenAiError::MalformedResponse(format!(
            "the `{field_name}` of the OpenAI Responses response is not text"
        ))),
    }
}

fn read_incomplete_reason(response: &Value) -> Result<Option<&str>, OpenAiError> {
    match response.get("incomplete_details") {
        None | Some(Value::Null) => Ok(None),
        Some(details @ Value::Object(_)) => read_end_field(details, "reason"),
        Some(_) => Err(OpenAiError::MalformedResponse(
            "the `incomplete_details` of the OpenAI Responses response is not an object".to_owned(),
        )),
    }
}

/// Read a complete response. `json` is its text, or the text of the stream frame that has it.
pub(super) async fn ingest_response_object(
    acc: &mut StreamAccumulator,
    response: &Value,
    json: &str,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_gate: &mut EventGate<'_>,
    mode: ResponseIngestMode,
) -> Result<(), OpenAiError> {
    let emit_text_deltas = mode == ResponseIngestMode::Body;
    if let Some(id) = response
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
    {
        acc.response_id = Some(id.to_owned());
    }
    ensure_acknowledged(acc, ctx, event_gate).await?;

    if let Some(status) = read_end_field(response, "status")? {
        acc.status = Some(status.to_owned());
        if status == "failed" {
            let (code, message) =
                ERROR_FORMAT.read_error(response.get("error"), "OpenAI response status failed");
            return Err(OpenAiError::ProviderResponseFailed { code, message });
        }
    }
    match mode {
        ResponseIngestMode::StreamIncomplete => {
            acc.status.get_or_insert_with(|| "incomplete".to_owned());
        }
        ResponseIngestMode::StreamCancelled => {
            acc.status = Some("cancelled".to_owned());
        }
        ResponseIngestMode::Body | ResponseIngestMode::StreamCompleted => {}
    }

    if let Some(reason) = read_incomplete_reason(response)? {
        acc.incomplete_reason = Some(reason.to_owned());
    }

    if let Some(usage) = response.get("usage").and_then(parse_token_usage) {
        acc.usage = Some(usage);
    }
    if response.get("store").and_then(Value::as_bool) == Some(false) {
        acc.is_unstored = true;
    }

    if let Some(output_arr) = response.get("output").and_then(Value::as_array) {
        // Pre-scan all output items for refusal parts before flushing held-back markup or
        // healing/emitting any text or reasoning deltas.
        for item in output_arr {
            ingest_message_refusals(acc, item, event_gate).await?;
        }

        // Refused, content-filtered, and aborted/cancelled responses must never flush held-back
        // StreamMarkupHealer bytes, run one-shot healing / loop checks, or emit deltas.
        if acc.is_isolated_or_aborted() {
            return Ok(());
        }

        let item_texts = if output_arr.iter().any(|item| reasoning_item(item).is_some()) {
            response_output_items(json)
        } else {
            Vec::new()
        };
        let preexisting_indices: HashSet<usize> = acc.items.keys().copied().collect();
        // Streamed items that an item of this response names by its ID.
        let known_indices: HashSet<usize> = output_arr
            .iter()
            .filter_map(|item| {
                let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
                let id = normalize_item_id(item.get("id").and_then(Value::as_str))?;
                let known_idx = acc.item_id_to_index.get(id).copied()?;
                acc.items
                    .get(&known_idx)
                    .is_none_or(|state| state.matches_type(item_type))
                    .then_some(known_idx)
            })
            .collect();
        let mut claimed_indices: HashSet<usize> = HashSet::new();

        for (idx, item) in output_arr.iter().enumerate() {
            let item_id_opt = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
            let call_id_opt = item
                .get("call_id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());

            let target_idx = if let Some(existing_idx) = item_id_opt
                .and_then(|id| acc.item_id_to_index.get(id).copied())
                .filter(|existing_idx| {
                    !claimed_indices.contains(existing_idx)
                        && acc
                            .items
                            .get(existing_idx)
                            .is_none_or(|state| state.matches_type(item_type))
                }) {
                existing_idx
            } else if let Some(matched_idx) =
                match_streamed_item(acc, idx, item_type, call_id_opt, |streamed_idx| {
                    preexisting_indices.contains(&streamed_idx)
                        && !claimed_indices.contains(&streamed_idx)
                        && !known_indices.contains(&streamed_idx)
                })
            {
                matched_idx
            } else if !acc.items.contains_key(&idx) {
                idx
            } else {
                acc.next_free_index()?
            };

            let existed_before = acc.items.contains_key(&target_idx);
            if item_type == "message" && acc.active_text_index == Some(target_idx) {
                flush_active_text(acc, event_gate).await?;
            }
            let Some(stored_idx) =
                ingest_output_item(acc, target_idx, item, id_alloc, true, event_gate).await?
            else {
                continue;
            };

            claimed_indices.insert(stored_idx);
            if let Some(item_json) = item_texts.get(idx) {
                acc.keep_signed_item(stored_idx, item_json);
            }
            if emit_text_deltas && (!existed_before || stored_idx != target_idx) {
                send_message_text(acc, stored_idx, event_gate).await?;
            }
        }
    }

    Ok(())
}

/// Send the text of the item at `index` as one delta when it is a message with text.
async fn send_message_text(
    acc: &StreamAccumulator,
    index: usize,
    event_gate: &mut EventGate<'_>,
) -> Result<(), OpenAiError> {
    let Some(OutputItemState::Text { text }) = acc.items.get(&index) else {
        return Ok(());
    };
    if text.is_empty() {
        return Ok(());
    }

    send_event(
        event_gate,
        ProviderEvent::TextDelta {
            delta: text.clone(),
        },
    )
    .await
}

pub(super) async fn ingest_output_item(
    acc: &mut StreamAccumulator,
    output_index: usize,
    item: &Value,
    id_alloc: &LogicalCallIdAllocator,
    is_final: bool,
    event_gate: &mut EventGate<'_>,
) -> Result<Option<usize>, OpenAiError> {
    let item_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    if !is_supported_output_item_type(item_type) {
        return Ok(None);
    }

    let raw_item_id = item
        .get("id")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let target_index = acc.resolve_ingest_index(output_index, raw_item_id.as_deref(), item_type)?;
    acc.record_item_id(raw_item_id.as_deref(), target_index);

    match item_type {
        "function_call" => {
            let raw_call_id = item
                .get("call_id")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
            let tool_name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            // Empty arguments never replace the ones that arrived.
            let raw_args = item
                .get("arguments")
                .and_then(Value::as_str)
                .filter(|args| !args.is_empty());

            if let Some(OutputItemState::FunctionCall(existing)) = acc.items.get_mut(&target_index)
            {
                let existing_call_id = existing
                    .raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                let incoming_call_id = raw_call_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|value| !value.is_empty());
                match (existing_call_id, incoming_call_id) {
                    (Some(ex), Some(inc)) if ex != inc => {
                        let native_id = scrub_error_label(inc);
                        return Err(OpenAiError::MalformedNativeCorrelation {
                            kind: MalformedCorrelationKind::ConflictingCallId,
                            logical_call_ids: vec![existing.logical_call_id],
                            detail: format!(
                                "output_index {target_index} ({}) supplied conflicting native call_id `{native_id}` (previously `{}`); batch rejected before execution",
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
                if existing
                    .raw_item_id
                    .as_deref()
                    .unwrap_or("")
                    .trim()
                    .is_empty()
                {
                    if let Some(iid) = raw_item_id {
                        existing.raw_item_id = Some(iid);
                    }
                }
                if existing.tool_name.is_empty() && !tool_name.is_empty() {
                    existing.tool_name = tool_name;
                }
                if is_final {
                    if let Some(args) = raw_args {
                        existing.final_arguments = Some(args.to_owned());
                    }
                } else if let Some(args) = raw_args {
                    if existing.arguments_buf.is_empty() {
                        args.clone_into(&mut existing.arguments_buf);
                    }
                }
            } else {
                let logical_call_id = id_alloc.allocate()?;
                acc.items.insert(
                    target_index,
                    OutputItemState::FunctionCall(PendingFunctionCall {
                        logical_call_id,
                        raw_call_id,
                        raw_item_id,
                        tool_name,
                        arguments_buf: if is_final {
                            String::new()
                        } else {
                            raw_args.unwrap_or("").to_owned()
                        },
                        final_arguments: if is_final {
                            raw_args.map(ToOwned::to_owned)
                        } else {
                            None
                        },
                    }),
                );
            }
        }

        "message" => {
            let mut extracted_text = String::new();
            if let Some(content_arr) = item.get("content").and_then(Value::as_array) {
                for part in content_arr {
                    if matches!(
                        part.get("type").and_then(Value::as_str),
                        Some("output_text" | "text")
                    ) {
                        if let Some(text) = part.get("text").and_then(Value::as_str) {
                            extracted_text.push_str(text);
                        }
                    }
                }
            }
            if acc.streamed_text_indices.contains(&target_index) {
                acc.items
                    .entry(target_index)
                    .or_insert_with(|| OutputItemState::Text {
                        text: String::new(),
                    });
            } else {
                let healed_text = if extracted_text.is_empty() {
                    String::new()
                } else {
                    acc.streamed_text_indices.insert(target_index);
                    let healed = acc.stream_guard.heal_one_shot_text(&extracted_text)?;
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
                    healed.text_delta
                };
                match acc.items.entry(target_index) {
                    std::collections::btree_map::Entry::Occupied(mut occ) => {
                        if let OutputItemState::Text { text } = occ.get_mut() {
                            if text.is_empty() && !healed_text.is_empty() {
                                *text = healed_text;
                            }
                        }
                    }
                    std::collections::btree_map::Entry::Vacant(vac) => {
                        vac.insert(OutputItemState::Text { text: healed_text });
                    }
                }
            }
        }

        "reasoning" => {
            let mut reasoning_text = String::new();
            if let Some(summary_arr) = item.get("summary").and_then(Value::as_array) {
                for part in summary_arr {
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if !reasoning_text.is_empty() {
                            reasoning_text.push('\n');
                        }
                        reasoning_text.push_str(text);
                    }
                }
            }
            if !reasoning_text.is_empty() && !acc.streamed_reasoning_indices.contains(&target_index)
            {
                acc.stream_guard.push_reasoning(&reasoning_text)?;
                acc.streamed_reasoning_indices.insert(target_index);
            }
            let signature = item
                .get("encrypted_content")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);

            match acc.items.entry(target_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    if let OutputItemState::Reasoning {
                        text,
                        signature: existing_sig,
                        ..
                    } = occ.get_mut()
                    {
                        if text.is_empty() && !reasoning_text.is_empty() {
                            *text = reasoning_text;
                        }
                        if existing_sig.is_none() {
                            *existing_sig = signature;
                        }
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    vac.insert(OutputItemState::Reasoning {
                        text: reasoning_text,
                        signature,
                        signed_item: None,
                    });
                }
            }
        }

        "web_search_call"
        | "file_search_call"
        | "code_interpreter_call"
        | "computer_call"
        | "image_generation_call" => {
            match acc.items.entry(target_index) {
                std::collections::btree_map::Entry::Occupied(mut occ) => {
                    // The same item again, now with its id or its final fields.
                    if let OutputItemState::ProviderCall {
                        provider_item_id,
                        tool_name,
                        arguments_json,
                        ..
                    } = occ.get_mut()
                    {
                        if tool_name == item_type {
                            if provider_item_id
                                .as_deref()
                                .map(str::trim)
                                .is_none_or(str::is_empty)
                            {
                                *provider_item_id = raw_item_id;
                            }
                            *arguments_json = item.clone();
                        }
                    }
                }
                std::collections::btree_map::Entry::Vacant(vac) => {
                    let logical_call_id = id_alloc.allocate()?;
                    vac.insert(OutputItemState::ProviderCall {
                        logical_call_id,
                        provider_item_id: raw_item_id,
                        tool_name: item_type.to_owned(),
                        arguments_json: item.clone(),
                    });
                }
            }
        }

        _ => return Ok(None),
    }

    Ok(Some(target_index))
}

/// Find the streamed item that an item of the complete response repeats, when its ID is not known.
///
/// Events can lack the item ID, and some servers give each item a new ID in the complete response.
/// A call is found by its `call_id`, and any other item by its position, which is the
/// `output_index` of its events.
fn match_streamed_item(
    acc: &StreamAccumulator,
    idx: usize,
    item_type: &str,
    call_id: Option<&str>,
    is_unmatched: impl Fn(usize) -> bool,
) -> Option<usize> {
    if item_type == "function_call" && call_id.is_some() {
        let has_call_id = |item: &OutputItemState| {
            matches!(item, OutputItemState::FunctionCall(fc)
                if fc.raw_call_id.as_deref().map(str::trim) == call_id)
        };
        let same_call = acc
            .items
            .iter()
            .find(|&(&streamed_idx, item)| is_unmatched(streamed_idx) && has_call_id(item));
        if let Some((&streamed_idx, _)) = same_call {
            return Some(streamed_idx);
        }
    }

    let is_same_kind = acc.items.get(&idx)?.matches_type(item_type);
    (is_same_kind && is_unmatched(idx)).then_some(idx)
}

pub(crate) fn parse_token_usage(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let input_tokens = val.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
    let output_tokens = val
        .get("output_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cached_input_tokens = val
        .pointer("/input_tokens_details/cached_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let reasoning_tokens = val
        .pointer("/output_tokens_details/reasoning_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Some(TokenUsage {
        input_tokens,
        output_tokens,
        cached_input_tokens,
        reasoning_tokens,
    })
}
