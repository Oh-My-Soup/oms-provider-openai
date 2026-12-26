//! Input items of a Responses request.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    mem,
};

use oms_contracts::{
    BlobRef, BlobVerificationError, ContentBlock, LogicalCallId, ProviderCallId, ToolCallSpec,
    ToolOutcome, ToolOutput, ToolResultBlock,
};
use oms_provider_support::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadLookup, MAX_INLINE_IMAGE_BYTES,
    MissingNativeCallId, encode_tool_outcome, order_tool_results, resolve_and_encode_image_ref,
    scrub_error_label,
};
use serde::Serialize;
use serde_json::{Value, json, value::RawValue};

use super::EncodeOptions;
use crate::error::{MalformedCorrelationKind, OpenAiError};

/// Images by blob and declared media type.
pub(crate) type ImageSet = BTreeSet<(BlobRef, String)>;

/// The `input` of a request that is being built.
#[derive(Debug, Default)]
pub(crate) struct InputItems {
    pub(crate) items: Vec<Value>,
    /// Exact JSON text of the items that must be sent as the API returned them, by index.
    pub(crate) verbatim: BTreeMap<usize, String>,
    /// Whether at least one replayed encrypted reasoning item was pushed into `items`.
    pub(crate) has_encrypted_reasoning: bool,
    /// Images that the server has as data and not as placeholder text.
    pub(crate) native_images: ImageSet,
}

impl InputItems {
    pub(crate) fn push_user_text(&mut self, text: &str) {
        self.items.push(json!({
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": text }],
        }));
    }

    pub(crate) fn push_verbatim(&mut self, item_json: &str) -> Result<(), OpenAiError> {
        let item = serde_json::from_str(item_json)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        self.verbatim.insert(self.items.len(), item_json.to_owned());
        self.items.push(item);
        Ok(())
    }

    pub(crate) fn push_verbatim_reasoning(&mut self, item_json: &str) -> Result<(), OpenAiError> {
        self.push_verbatim(item_json)?;
        self.has_encrypted_reasoning = true;
        Ok(())
    }

    /// Append verified replacement history items from a [`oms_contracts::ReplayMode::NativeCompaction`]
    /// attachment, preserving exact verbatim JSON text whenever captured for encrypted or opaque
    /// compaction items.
    pub(crate) fn push_compaction_history(
        &mut self,
        history: &[Value],
        verbatim_items: &BTreeMap<usize, String>,
    ) -> Result<(), OpenAiError> {
        for (idx, item) in history.iter().enumerate() {
            if let Some(raw_json) = verbatim_items.get(&idx) {
                self.push_verbatim(raw_json)?;
            } else {
                self.items.push(item.clone());
            }
        }
        Ok(())
    }
}

/// Part of an assistant message: reasoning and the output that follows it.
///
/// The API rejects a reasoning item without the output that followed it, so reasoning is only
/// sent together with output.
#[derive(Debug, Default)]
pub(super) struct AssistantSegment<'a> {
    reasoning_items: Vec<&'a str>,
    text_parts: Vec<Value>,
    function_calls: Vec<Value>,
}

impl<'a> AssistantSegment<'a> {
    fn has_output(&self) -> bool {
        !self.text_parts.is_empty() || !self.function_calls.is_empty()
    }

    /// Add a stored reasoning item. It starts a new segment when this one has output.
    pub(super) fn push_reasoning(
        &mut self,
        item_json: &'a str,
        input: &mut InputItems,
    ) -> Result<(), OpenAiError> {
        if self.has_output() {
            mem::take(self).write_to(input)?;
        }
        self.reasoning_items.push(item_json);
        Ok(())
    }

    pub(super) fn push_text(&mut self, text: &str) {
        self.text_parts
            .push(json!({ "type": "output_text", "text": text }));
    }

    /// Add a host call, with the ID that `call_ids` has for it, or else its own native ID.
    pub(super) fn push_function_call(
        &mut self,
        call: &ToolCallSpec,
        call_ids: &HashMap<LogicalCallId, ProviderCallId>,
    ) -> Result<(), OpenAiError> {
        self.function_calls
            .push(encode_function_call(call, call_ids)?);
        Ok(())
    }

    /// Note output that is not sent back, such as a hosted tool call. Reasoning right before it
    /// has lost its output.
    pub(super) fn skip_output(&mut self) {
        if !self.has_output() {
            self.reasoning_items.clear();
        }
    }

    /// Append the reasoning, the text and then the calls. Reasoning without output is left out.
    pub(super) fn write_to(self, input: &mut InputItems) -> Result<(), OpenAiError> {
        if !self.has_output() {
            return Ok(());
        }
        for item_json in self.reasoning_items {
            input.push_verbatim_reasoning(item_json)?;
        }
        if !self.text_parts.is_empty() {
            input.items.push(json!({
                "type": "message",
                "role": "assistant",
                "content": self.text_parts,
            }));
        }
        input.items.extend(self.function_calls);
        Ok(())
    }
}

fn encode_function_call(
    spec: &ToolCallSpec,
    call_ids: &HashMap<LogicalCallId, ProviderCallId>,
) -> Result<Value, OpenAiError> {
    let native_call_id = call_ids
        .get(&spec.logical_call_id)
        .or(spec.provider_call_id.as_ref())
        .map(|id| id.as_str().trim())
        .filter(|call_id| !call_id.is_empty())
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
    let arguments = serde_json::to_string(&spec.arguments_json)
        .map_err(|error| OpenAiError::Json(error.to_string()))?;
    Ok(json!({
        "type": "function_call",
        "call_id": native_call_id,
        "name": spec.tool_name,
        "arguments": arguments,
    }))
}

#[derive(Serialize)]
#[serde(untagged)]
enum WireValue<'a> {
    Plain(&'a Value),
    Verbatim(&'a RawValue),
    Input(Vec<Self>),
}

/// Serialize a request `body`, with the exact text of the `verbatim` input items.
pub(crate) fn serialize_body(
    body: &Value,
    verbatim: &BTreeMap<usize, String>,
) -> Result<Vec<u8>, serde_json::Error> {
    let Some(fields) = body.as_object().filter(|_| !verbatim.is_empty()) else {
        return serde_json::to_vec(body);
    };
    let mut wire_fields: BTreeMap<&str, WireValue<'_>> = BTreeMap::new();
    for (name, value) in fields {
        let wire_value = match value {
            Value::Array(items) if name == "input" => WireValue::Input(
                items
                    .iter()
                    .enumerate()
                    .map(|(index, item)| match verbatim.get(&index) {
                        Some(item_json) => {
                            serde_json::from_str::<&RawValue>(item_json).map(WireValue::Verbatim)
                        }
                        None => Ok(WireValue::Plain(item)),
                    })
                    .collect::<Result<_, _>>()?,
            ),
            _ => WireValue::Plain(value),
        };
        wire_fields.insert(name, wire_value);
    }
    serde_json::to_vec(&wire_fields)
}

/// Resolve and encode a canonical [`ContentBlock::ImageRef`].
///
/// Returns `Ok(None)` when no [`oms_provider_support::ImagePayloadResolver`] is configured,
/// when a GIF contains multiple frames, or when the image cannot be sent (`MissingPayload`,
/// `UnsupportedMediaType`, `EmptyPayload`, `PayloadTooLarge`, or `NotContentAddressed`), allowing
/// callers to preserve an explicit text placeholder instead of wedging a session on historical or
/// imported images. Content-addressed SHA-256 digest mismatches
/// (`ImageEncodeError::DigestMismatch`) still fail closed (`CS-34`).
pub(crate) fn resolve_image_block(
    blob_ref: &BlobRef,
    media_type: &str,
    options: &EncodeOptions<'_>,
) -> Result<Option<EncodedImageBlock>, OpenAiError> {
    let Some(resolver) = options.image_resolver else {
        return Ok(None);
    };
    if media_type.trim().eq_ignore_ascii_case("image/gif") {
        let bytes =
            match resolver.resolve_image_bytes(blob_ref, "image/gif", MAX_INLINE_IMAGE_BYTES) {
                ImagePayloadLookup::Found(bytes) => bytes,
                ImagePayloadLookup::Missing | ImagePayloadLookup::TooLarge { .. } => {
                    return Ok(None);
                }
            };
        if bytes.is_empty() {
            return Ok(None);
        }
        match blob_ref.verify_sha256_bytes(&bytes) {
            Ok(()) => {}
            Err(BlobVerificationError::NotContentAddressed { .. }) => return Ok(None),
            Err(error @ BlobVerificationError::Mismatch(_)) => {
                return Err(OpenAiError::ImageEncode(ImageEncodeError::DigestMismatch(
                    error,
                )));
            }
        }
        if gif_has_multiple_frames(&bytes) {
            return Ok(None);
        }
        return degradable_image_result(EncodedImageBlock::from_bytes(
            media_type,
            &bytes,
            options.image_detail,
        ));
    }
    degradable_image_result(resolve_and_encode_image_ref(
        blob_ref,
        media_type,
        resolver,
        options.image_detail,
    ))
}

fn degradable_image_result(
    result: Result<EncodedImageBlock, ImageEncodeError>,
) -> Result<Option<EncodedImageBlock>, OpenAiError> {
    match result {
        Ok(encoded) => Ok(Some(encoded)),
        Err(error @ ImageEncodeError::DigestMismatch(_)) => Err(OpenAiError::ImageEncode(error)),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::NotContentAddressed { .. },
        ) => Ok(None),
    }
}

fn gif_has_multiple_frames(bytes: &[u8]) -> bool {
    if !(bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) || bytes.len() < 13 {
        return false;
    }
    let packed = bytes.get(10).copied().unwrap_or_default();
    let global_table_len = if packed & 0x80 == 0 {
        0
    } else {
        6usize << usize::from(packed & 0x07)
    };
    let Some(mut offset) = 13usize.checked_add(global_table_len) else {
        return false;
    };
    let mut frame_count = 0usize;
    while let Some(marker) = bytes.get(offset).copied() {
        match marker {
            0x2C => {
                frame_count = frame_count.saturating_add(1);
                if frame_count > 1 {
                    return true;
                }
                let Some(packed) = bytes.get(offset.saturating_add(9)).copied() else {
                    return false;
                };
                offset = offset.saturating_add(10);
                if packed & 0x80 != 0 {
                    offset = offset.saturating_add(6usize << usize::from(packed & 0x07));
                }
                // LZW minimum code size precedes the image-data sub-block sequence.
                offset = offset.saturating_add(1);
                let Some(next) = skip_gif_sub_blocks(bytes, offset) else {
                    return false;
                };
                offset = next;
            }
            0x21 => {
                // Extension introducer and label precede a sub-block sequence.
                let Some(next) = skip_gif_sub_blocks(bytes, offset.saturating_add(2)) else {
                    return false;
                };
                offset = next;
            }
            _ => return false,
        }
    }
    false
}

fn skip_gif_sub_blocks(bytes: &[u8], mut offset: usize) -> Option<usize> {
    loop {
        let len = usize::from(*bytes.get(offset)?);
        offset = offset.checked_add(1)?;
        if len == 0 {
            return Some(offset);
        }
        offset = offset.checked_add(len)?;
        if offset > bytes.len() {
            return None;
        }
    }
}

/// Encode an image as data and note it in `native_images`, or else as placeholder text.
pub(super) fn encode_image_part(
    blob_ref: &BlobRef,
    media_type: &str,
    options: &EncodeOptions<'_>,
    native_images: &mut ImageSet,
) -> Result<Value, OpenAiError> {
    let Some(encoded_img) = resolve_image_block(blob_ref, media_type, options)? else {
        return Ok(json!({
            "type": "input_text",
            "text": format!("[image_ref: {media_type} {blob_ref}]"),
        }));
    };
    native_images.insert((blob_ref.clone(), media_type.to_owned()));
    Ok(encoded_img.to_openai_responses_input_image_block())
}

pub(super) fn emit_ordered_tool_results(
    results: &[&ToolResultBlock],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>)],
    options: &EncodeOptions<'_>,
    input: &mut InputItems,
) -> Result<(), OpenAiError> {
    let ordered = order_tool_results(results, call_id_by_logical, expected_call_order).map_err(
        |MissingNativeCallId { result }| OpenAiError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyCallId,
            logical_call_ids: vec![result.logical_call_id],
            native_call_id: None,
            detail: format!(
                "cannot encode function_call_output for `{}` ({}) without native ProviderCallId",
                scrub_error_label(&result.tool_name),
                result.logical_call_id
            ),
        },
    )?;

    for (native_id, result) in ordered {
        let output_value =
            encode_responses_tool_outcome(&result.outcome, options, &mut input.native_images)?;
        input.items.push(json!({
            "type": "function_call_output",
            "call_id": native_id,
            "output": output_value,
        }));
    }

    Ok(())
}

fn encode_responses_tool_outcome(
    outcome: &ToolOutcome,
    options: &EncodeOptions<'_>,
    native_images: &mut ImageSet,
) -> Result<Value, OpenAiError> {
    if let ToolOutcome::Completed { output } = outcome {
        if tool_output_has_images(output) && options.image_resolver.is_some() {
            let mut parts: Vec<Value> = Vec::with_capacity(output.content_blocks.len());
            let mut resolved_any_image = false;
            for block in &output.content_blocks {
                match block {
                    ContentBlock::Text { text } => {
                        parts.push(json!({ "type": "input_text", "text": text }));
                    }
                    ContentBlock::ImageRef {
                        blob_ref,
                        media_type,
                    } => {
                        let part = encode_image_part(blob_ref, media_type, options, native_images)?;
                        resolved_any_image |=
                            part.get("type").and_then(Value::as_str) == Some("input_image");
                        parts.push(part);
                    }
                    ContentBlock::ArtifactRef {
                        blob_ref,
                        media_type,
                        label,
                    } => {
                        let display = label.as_deref().unwrap_or(blob_ref.as_str());
                        parts.push(json!({
                            "type": "input_text",
                            "text": format!("[artifact: {display} ({media_type})]"),
                        }));
                    }
                    ContentBlock::Redacted { reason, .. } => {
                        parts.push(json!({
                            "type": "input_text",
                            "text": format!("[redacted: {reason}]"),
                        }));
                    }
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            if resolved_any_image {
                return Ok(Value::Array(parts));
            }
        }
    }
    Ok(Value::String(encode_tool_outcome(outcome)))
}

fn tool_output_has_images(output: &ToolOutput) -> bool {
    output
        .content_blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::ImageRef { .. }))
}
