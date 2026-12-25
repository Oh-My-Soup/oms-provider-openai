//! `OpenAI` Responses API request encoding with Valid Continuation Mode and
//! Canonical Full-History Fallback Mode (RFC-0001 §4.4 Slot 1, R9–R11, B4, Scenario 12).
//!
//! Guarantees:
//! - Valid unexpired matching [`oms_contracts::Continuation`] encodes `previous_response_id`
//!   + delta items only.
//! - A missing, expired, invalidated, or mismatched continuation discards `previous_response_id`
//!   and cleanly encodes full canonical transcript + frozen prompt contributions with zero
//!   duplicated native input and zero plaintext downgrade of signed/encrypted payloads.
//! - Full history has the stored encrypted reasoning items of the same account and model family,
//!   as the text that the API returned.
//! - Prompt contributions other than system instructions, such as memory, have the user role.
//! - Host-owned `function_call_output` items are emitted strictly in canonical call order
//!   correlated by native [`ProviderCallId`].
//! - Full history can have calls of a provider without native IDs, after a provider switch. Such a
//!   call and its result get the same derived ID, only in the request (see
//!   [`full_history_call_ids`]). A continuation never has one.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use oms_contracts::{
    BlobRef, CanonicalMessage, ConnectionEpoch, ContentBlock, ContentDigest, Continuation,
    ExecutionOwner, LogicalCallId, MessageRole, ModelRequestOptions, ProviderCallId,
    ProviderRequestPlan, ReplayCompatibilityKey, ToolDescriptor, ToolOutcome, ToolOutput,
    ToolResultBlock,
};
pub use oms_provider_support::encode_tool_outcome;
use oms_provider_support::{
    EncodedImageBlock, ImageDetail, ImageEncodeError, ImagePayloadResolver, MissingNativeCallId,
    extract_host_call_order, full_history_call_ids, has_native_call_ids, join_instructions,
    native_call_ids, order_tool_results, resolve_and_encode_image_ref,
    resolve_request_contributions, scrub_error_label, turn_local_position,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

use self::input_items::{AssistantSegment, ImageSet, InputItems, serialize_body};
use crate::{
    config::{
        OpenAiResponsesConfig, PROVIDER_MODULE_ID, map_openai_cache_retention,
        map_openai_service_tier,
    },
    error::{MalformedCorrelationKind, OpenAiError},
    replay::{ReplayPayloadStore, load_reasoning_items},
};

pub(crate) mod input_items;

/// Value of `include` that asks for encrypted reasoning.
const INCLUDE_ENCRYPTED_REASONING: &str = "reasoning.encrypted_content";

/// Options controlling request encoding (time, connection epoch fencing, contribution lookup,
/// multimodal image resolution, additive model request options, and replay of encrypted reasoning).
pub struct EncodeOptions<'a> {
    pub now_unix_ms: u64,
    pub expected_connection_epoch: Option<ConnectionEpoch>,
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    /// Optional resolver loading raw image bytes for canonical [`ContentBlock::ImageRef`] blocks.
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    /// Optional vision detail hint forwarded on encoded inline images.
    pub image_detail: Option<ImageDetail>,
    /// Optional additive request options (`ServiceTier`, `CacheRetention`, `SamplingParams`).
    pub request_options: Option<&'a ModelRequestOptions>,
    /// Store with the encrypted reasoning items. Without it, the request neither asks for them nor
    /// has any.
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
    /// Send the full history even when the continuation is valid, because the server lost the
    /// response.
    pub force_full_history_fallback: bool,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new(now_unix_ms: u64) -> Self {
        Self {
            now_unix_ms,
            expected_connection_epoch: None,
            contribution_resolver: None,
            image_resolver: None,
            image_detail: None,
            request_options: None,
            replay_store: None,
            force_full_history_fallback: false,
        }
    }

    pub const fn with_connection_epoch(mut self, epoch: ConnectionEpoch) -> Self {
        self.expected_connection_epoch = Some(epoch);
        self
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    pub const fn with_image_detail(mut self, detail: ImageDetail) -> Self {
        self.image_detail = Some(detail);
        self
    }

    pub const fn with_request_options(mut self, request_options: &'a ModelRequestOptions) -> Self {
        self.request_options = Some(request_options);
        self
    }

    pub const fn with_replay_store(mut self, store: &'a dyn ReplayPayloadStore) -> Self {
        self.replay_store = Some(store);
        self
    }

    pub const fn with_force_full_history_fallback(mut self, force: bool) -> Self {
        self.force_full_history_fallback = force;
        self
    }
}

/// Resolve and encode a canonical [`ContentBlock::ImageRef`].
///
/// Returns `Ok(None)` when no [`ImagePayloadResolver`] is configured or when the image cannot be
/// sent (`MissingPayload`, `UnsupportedMediaType`, `EmptyPayload`, `PayloadTooLarge`, or
/// `NotContentAddressed`), allowing callers to preserve an explicit text placeholder instead of
/// wedging a session on historical or imported images. Content-addressed SHA-256 digest
/// mismatches (`ImageEncodeError::DigestMismatch`) still fail closed (`CS-34`).
pub(crate) fn resolve_image_block(
    blob_ref: &BlobRef,
    media_type: &str,
    options: &EncodeOptions<'_>,
) -> Result<Option<EncodedImageBlock>, OpenAiError> {
    let Some(resolver) = options.image_resolver else {
        return Ok(None);
    };
    match resolve_and_encode_image_ref(blob_ref, media_type, resolver, options.image_detail) {
        Ok(encoded) => Ok(Some(encoded)),
        Err(ImageEncodeError::DigestMismatch(mismatch)) => Err(OpenAiError::ImageEncode(
            ImageEncodeError::DigestMismatch(mismatch),
        )),
        Err(
            ImageEncodeError::MissingPayload { .. }
            | ImageEncodeError::EmptyPayload { .. }
            | ImageEncodeError::PayloadTooLarge { .. }
            | ImageEncodeError::UnsupportedMediaType { .. }
            | ImageEncodeError::NotContentAddressed { .. },
        ) => Ok(None),
    }
}

/// Encode an image as data and note it in `native_images`, or else as placeholder text.
fn encode_image_part(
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

/// Selected replay strategy for an encoded `OpenAI` Responses request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestReplayStrategy {
    /// Incremental continuation using `previous_response_id` + delta items only.
    Continuation,
    /// Full canonical transcript replay (Scenario 12 fallback; zero `previous_response_id`).
    CanonicalFullHistoryFallback { reason: FallbackReason },
}

/// Reason why canonical full-history fallback was selected over incremental continuation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    NoContinuation,
    MissingPreviousResponseId,
    Expired,
    ServerRejectedContinuation,
    ConnectionEpochMismatch,
    /// The continuation does not say which contributions the server has.
    UnknownContributions,
    AcknowledgedPrefixMismatch,
    ProjectionDigestMismatch,
    IncompatibleReplayAttachment,
    EmptyDelta,
    StaleTurnLag,
    MissingNativeCallId,
}

/// Output of [`encode_responses_request`] / [`encode_responses_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedResponsesRequest {
    /// Serialized `OpenAI` Responses JSON request body.
    pub body: Value,
    /// Exact JSON text of the encrypted reasoning items in `body["input"]`, by index.
    pub verbatim_input: BTreeMap<usize, String>,
    /// Whether incremental continuation or full canonical fallback was selected.
    pub strategy: RequestReplayStrategy,
    /// Projection digest covering ALL messages currently in `plan.messages`, used
    /// to mint the next turn's [`oms_contracts::Continuation`] and [`oms_contracts::ReplayAttachment`].
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Injection IDs of the contributions that the server has after this request, for
    /// `Continuation::delivered_injection_ids`.
    pub delivered_injection_ids: BTreeSet<String>,
}

impl EncodedResponsesRequest {
    /// The bytes to send: `body`, with the exact text of the `verbatim_input` items.
    pub fn body_bytes(&self) -> Result<Vec<u8>, OpenAiError> {
        serialize_body(&self.body, &self.verbatim_input)
            .map_err(|error| OpenAiError::Json(error.to_string()))
    }

    /// Whether the request asks for encrypted reasoning or contains some.
    pub(crate) fn uses_encrypted_reasoning(&self) -> bool {
        self.body.get("include").is_some() || !self.verbatim_input.is_empty()
    }
}

/// Normalize a requested reasoning effort string for the `OpenAI` Responses API
/// (`"minimal"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`), returning `None` when
/// disabled (`"off"`, `"none"`, `"disabled"`, or empty) or unrecognized.
pub fn normalize_responses_reasoning_effort(effort: &str) -> Option<&'static str> {
    match effort.trim().to_ascii_lowercase().as_str() {
        "minimal" => Some("minimal"),
        "low" => Some("low"),
        "medium" => Some("medium"),
        "high" => Some("high"),
        "xhigh" | "max" => Some("xhigh"),
        _ => None,
    }
}

/// Resolve the effective model name for a request plan (`plan.model` falls back to `config.model`).
pub fn effective_model<'a>(
    config: &'a OpenAiResponsesConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    let plan_model = plan.model.trim();
    if plan_model.is_empty() {
        config.model.trim()
    } else {
        plan_model
    }
}

/// Deterministically compute the projection digest for a prefix of `plan.messages`
/// matching `covered_entries`.
///
/// Includes:
/// - full [`ReplayCompatibilityKey`] (`provider_impl`, `api_family`, `endpoint`,
///   `account_scope`, `model_compat_class`, `encoding_rev`)
/// - effective model & `instructions_override`
/// - canonical tool descriptors
/// - immutable content identity of prefix-region frozen `InjectionReceipt`s
///   (ignoring mutable `delivery_state` / `delivered_at_unix_ms` transitions)
/// - canonical messages in `covered_entries`.
///
/// This is the digest of a request whose images, if any, were sent as placeholder text. The digest
/// of a request with image data also has these images and their detail.
pub fn compute_projection_digest(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    compute_projection_digest_with_images(config, plan, covered_entries, &ImageSet::new(), None)
}

fn compute_projection_digest_with_images(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
    native_images: &ImageSet,
    image_detail: Option<ImageDetail>,
) -> ContentDigest {
    let reasoning_effort = config
        .reasoning_effort
        .as_deref()
        .and_then(normalize_responses_reasoning_effort);
    let settings = [
        ("model", json!(effective_model(config, plan))),
        ("instructions_override", json!(config.instructions_override)),
        ("reasoning_effort", json!(reasoning_effort)),
    ];
    // Digests are stored, so requests without image data must keep the one that they had.
    let image_setting = (!native_images.is_empty()).then(|| {
        let value = json!({ "detail": image_detail, "images": native_images });
        ("native_images", value)
    });
    oms_provider_support::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for(effective_model(config, plan)),
        settings.into_iter().chain(image_setting),
    )
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenAI` Responses API JSON request.
///
/// Convenience wrapper around [`encode_responses_request_with_options`].
pub fn encode_responses_request(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    now_unix_ms: u64,
) -> Result<EncodedResponsesRequest, OpenAiError> {
    encode_responses_request_with_options(config, plan, &EncodeOptions::new(now_unix_ms))
}

/// Encode a frozen [`ProviderRequestPlan`] into an `OpenAI` Responses API JSON request
/// with explicit encoding options (connection epoch check & optional contribution resolver).
pub fn encode_responses_request_with_options(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedResponsesRequest, OpenAiError> {
    config.validate()?;
    if let Some(request_options) = options.request_options {
        request_options.validate()?;
    }

    let compat_key = config.compatibility_key_for(effective_model(config, plan));
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();

    // Decide Valid Continuation Mode vs Canonical Full-History Fallback Mode (Scenario 12).
    let continuation_decision = if options.force_full_history_fallback {
        Err(FallbackReason::ServerRejectedContinuation)
    } else {
        evaluate_continuation(config, plan, &compat_key, options)
    };

    let (strategy, previous_response_id, delta_start, known_images) = match continuation_decision {
        Ok(continued) => (
            RequestReplayStrategy::Continuation,
            Some(continued.response_id),
            continued.delta_start,
            continued.native_images,
        ),
        Err(reason) => (
            RequestReplayStrategy::CanonicalFullHistoryFallback { reason },
            None,
            0usize,
            ImageSet::new(),
        ),
    };

    // Global lookup of host-owned LogicalCallId -> ProviderCallId across the entire canonical
    // transcript, so that tool results always correlate with their call.
    let call_id_by_logical = if strategy == RequestReplayStrategy::Continuation {
        native_call_ids(&plan.messages)
    } else {
        full_history_call_ids(&plan.messages)?
    };

    // Collect injection IDs already embedded inside canonical messages so we NEVER duplicate them.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }

    // Deterministically order & deduplicate non-embedded frozen prompt contributions.
    let delivered_injection_ids = plan
        .continuation
        .as_ref()
        .filter(|_| strategy == RequestReplayStrategy::Continuation)
        .and_then(|continuation| continuation.delivered_injection_ids.as_ref());
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        delivered_injection_ids,
    )?;

    // Assemble top-level instructions from config override + SystemInstructions contributions.
    let instructions = join_instructions(
        config.instructions_override.as_deref(),
        &contributions.system,
    );

    // The server has the reasoning of the turns before a continuation.
    let reasoning_items = match options.replay_store {
        Some(store) if strategy != RequestReplayStrategy::Continuation => {
            load_reasoning_items(plan, &compat_key, store)
        }
        _ => HashMap::new(),
    };

    // Contributions other than system instructions are data from modules such as memory, so they
    // do not get the authority of the system or developer role (RFC-0001 §4.4 Slot 2). Turn-local
    // ones go after the earlier exchanges, next to the user message of the turn.
    let mut input = InputItems {
        native_images: known_images,
        ..InputItems::default()
    };
    for text in &contributions.prefix {
        input.push_user_text(text);
    }

    // Only the delta in Continuation Mode, and the full history in Fallback Mode.
    let (known, new) = plan
        .messages
        .split_at_checked(delta_start)
        .unwrap_or((&[], &plan.messages));
    let (earlier, current) = new
        .split_at_checked(turn_local_position(new))
        .unwrap_or((new, &[]));
    encode_message_slice(
        earlier,
        &call_id_by_logical,
        last_call_order(known),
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
        last_call_order(earlier),
        &reasoning_items,
        options,
        &mut input,
    )?;

    let next_projection_digest = compute_projection_digest_with_images(
        config,
        plan,
        &covered_entries,
        &input.native_images,
        options.image_detail,
    );

    // Build OpenAI Responses request body.
    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(effective_model(config, plan).to_owned()),
    );
    body.insert("stream".to_owned(), Value::Bool(config.stream));
    body.insert("input".to_owned(), Value::Array(input.items));

    if let Some(instr) = instructions {
        body.insert("instructions".to_owned(), Value::String(instr));
    }
    if let Some(prev_id) = previous_response_id {
        body.insert("previous_response_id".to_owned(), Value::String(prev_id));
    }
    let effective_max_output_tokens = options
        .request_options
        .and_then(|request_opts| request_opts.sampling.as_ref()?.max_output_tokens())
        .or(config.max_output_tokens);
    if let Some(max_tokens) = effective_max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_tokens));
    }
    if let Some(store) = config.store_responses {
        body.insert("store".to_owned(), Value::Bool(store));
    }
    if let Some(request_opts) = options.request_options {
        if let Some(service_tier) = map_openai_service_tier(request_opts.service_tier) {
            body.insert(
                "service_tier".to_owned(),
                Value::String(service_tier.to_owned()),
            );
        }
        if let Some(cache_retention) = map_openai_cache_retention(request_opts.cache_retention) {
            body.insert(
                "prompt_cache_retention".to_owned(),
                Value::String(cache_retention.to_owned()),
            );
        }
        if let Some(sampling) = &request_opts.sampling {
            if let Some(temperature) = sampling.temperature() {
                body.insert("temperature".to_owned(), json!(temperature));
            }
            if let Some(top_p) = sampling.top_p() {
                body.insert("top_p".to_owned(), json!(top_p));
            }
        }
    }
    if let Some(effort) = config
        .reasoning_effort
        .as_deref()
        .and_then(normalize_responses_reasoning_effort)
    {
        body.insert("reasoning".to_owned(), json!({ "effort": effort }));
        // Models without reasoning reject this field.
        if options.replay_store.is_some() {
            body.insert("include".to_owned(), json!([INCLUDE_ENCRYPTED_REASONING]));
        }
    }
    if let Some(ref routing_key) = plan.cache_routing_key {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(routing_key.as_str().to_owned()),
        );
    }
    if !plan.tools.is_empty() {
        let encoded_tools: Vec<Value> = plan.tools.iter().map(encode_tool_descriptor).collect();
        body.insert("tools".to_owned(), Value::Array(encoded_tools));
    }

    Ok(EncodedResponsesRequest {
        body: Value::Object(body),
        verbatim_input: input.verbatim,
        strategy,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        delivered_injection_ids: contributions.delivered_injection_ids,
    })
}

/// A valid continuation: what the server has, and where the new messages start.
struct ContinuedResponse {
    response_id: String,
    delta_start: usize,
    native_images: ImageSet,
}

fn evaluate_continuation(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    options: &EncodeOptions<'_>,
) -> Result<ContinuedResponse, FallbackReason> {
    let cont = plan
        .continuation
        .as_ref()
        .ok_or(FallbackReason::NoContinuation)?;

    let prev_id = cont
        .previous_response_id
        .as_deref()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .ok_or(FallbackReason::MissingPreviousResponseId)?;

    if let Some(expires_at) = cont.expires_at_unix_ms {
        if options.now_unix_ms >= expires_at {
            return Err(FallbackReason::Expired);
        }
    }

    if cont.delivered_injection_ids.is_none() {
        return Err(FallbackReason::UnknownContributions);
    }

    if let Some(expected_epoch) = options.expected_connection_epoch {
        if cont.connection_epoch != expected_epoch {
            return Err(FallbackReason::ConnectionEpochMismatch);
        }
    }

    // Verify acknowledged_input is a non-empty exact prefix of plan.messages.
    let Some((acknowledged, mut delta)) = plan
        .messages
        .split_at_checked(cont.acknowledged_input.len())
    else {
        return Err(FallbackReason::AcknowledgedPrefixMismatch);
    };
    let Some(last_acknowledged) = acknowledged.last() else {
        return Err(FallbackReason::AcknowledgedPrefixMismatch);
    };
    for (message, expected_entry_id) in acknowledged.iter().zip(&cont.acknowledged_input) {
        if message.entry_id != *expected_entry_id {
            return Err(FallbackReason::AcknowledgedPrefixMismatch);
        }
    }

    // Check any provider-owned ReplayAttachment covering this exact prefix for compatibility.
    for att in &plan.replay_attachments {
        if att.owner.as_str() == PROVIDER_MODULE_ID
            && att.covered_entries == cont.acknowledged_input
        {
            if &att.compatibility_key != compat_key {
                return Err(FallbackReason::IncompatibleReplayAttachment);
            }
            if att.base_projection_digest != cont.projection_digest {
                return Err(FallbackReason::ProjectionDigestMismatch);
            }
        }
    }

    // Verify projection digest matches the exact acknowledged prefix under current config/tools.
    let native_images = continued_images(config, plan, cont, acknowledged, options)
        .ok_or(FallbackReason::ProjectionDigestMismatch)?;

    // Determine where new delta items start.
    // OpenAI's server already stores both `acknowledged_input` AND the single assistant output
    // turn produced by `previous_response_id`. If the runtime passed the unmodified Continuation
    // from the prior turn, `acknowledged_input` ends before that assistant message, so skip that
    // single assistant message cleanly without duplicating it.
    let mut delta_start = acknowledged.len();
    let unacknowledged_reply = delta.split_first().filter(|(first, _)| {
        last_acknowledged.role != MessageRole::Assistant && first.role == MessageRole::Assistant
    });
    if let Some((_, rest)) = unacknowledged_reply {
        delta = rest;
        delta_start += 1;
    }

    if delta.is_empty() {
        return Err(FallbackReason::EmptyDelta);
    }

    // If additional assistant turns exist in the delta, this continuation lags behind by multiple
    // turns and must fall back cleanly to full canonical replay.
    if delta
        .iter()
        .any(|message| message.role == MessageRole::Assistant)
    {
        return Err(FallbackReason::StaleTurnLag);
    }

    if !has_native_call_ids(delta, &native_call_ids(&plan.messages)) {
        return Err(FallbackReason::MissingNativeCallId);
    }

    Ok(ContinuedResponse {
        response_id: prev_id.to_owned(),
        delta_start,
        native_images,
    })
}

/// Images that the server has as data from the `acknowledged` messages of `continuation`.
///
/// Returns `None` when a request with these messages would now differ from what the server has,
/// for example because an image is available that was sent as placeholder text.
fn continued_images(
    config: &OpenAiResponsesConfig,
    plan: &ProviderRequestPlan,
    continuation: &Continuation,
    acknowledged: &[CanonicalMessage],
    options: &EncodeOptions<'_>,
) -> Option<ImageSet> {
    let is_unchanged = |native_images: &ImageSet| {
        let digest = compute_projection_digest_with_images(
            config,
            plan,
            &continuation.acknowledged_input,
            native_images,
            options.image_detail,
        );
        digest == continuation.projection_digest
    };
    let mut native_images = match options.image_resolver {
        Some(_) => sent_images(acknowledged),
        None => ImageSet::new(),
    };
    if is_unchanged(&native_images) {
        return Some(native_images);
    }

    // Loading all earlier images is slow, so it is only done when the server lacks one of them.
    let image_count = native_images.len();
    native_images.retain(|(blob_ref, media_type)| {
        matches!(
            resolve_image_block(blob_ref, media_type, options),
            Ok(Some(_))
        )
    });
    (native_images.len() < image_count && is_unchanged(&native_images)).then_some(native_images)
}

/// The images that a request with `messages` has, as data or as placeholder text.
fn sent_images(messages: &[CanonicalMessage]) -> ImageSet {
    messages
        .iter()
        .filter(|message| message.role != MessageRole::Assistant)
        .flat_map(|message| &message.content)
        .flat_map(|block| match block {
            ContentBlock::ToolResult(ToolResultBlock {
                outcome: ToolOutcome::Completed { output },
                ..
            }) => output.content_blocks.as_slice(),
            block => std::slice::from_ref(block),
        })
        .filter_map(|block| match block {
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            } => Some((blob_ref.clone(), media_type.clone())),
            _ => None,
        })
        .collect()
}

/// Map a canonical [`ToolDescriptor`] to an `OpenAI` Responses function tool definition.
pub fn encode_tool_descriptor(desc: &ToolDescriptor) -> Value {
    json!({
        "type": "function",
        "name": desc.tool_id,
        "description": desc.description,
        "parameters": desc.input_schema_json,
        // Without this field the API makes every parameter required.
        "strict": false,
    })
}

/// Call order of the last assistant message. Results in the messages that follow must have it, also
/// when the server has that message.
pub(crate) fn last_call_order(
    messages: &[CanonicalMessage],
) -> Vec<(LogicalCallId, Option<ProviderCallId>)> {
    messages
        .iter()
        .rfind(|message| message.role == MessageRole::Assistant)
        .map_or_default(extract_host_call_order)
}

pub(crate) fn encode_message_slice(
    messages: &[CanonicalMessage],
    call_id_by_logical: &HashMap<LogicalCallId, ProviderCallId>,
    mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>)>,
    reasoning_items: &HashMap<String, String>,
    options: &EncodeOptions<'_>,
    input: &mut InputItems,
) -> Result<(), OpenAiError> {
    let mut idx = 0;
    while let Some(msg) = messages.get(idx) {
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                #[expect(
                    clippy::unreachable,
                    reason = "the enclosing arm matches only System, Developer and User"
                )]
                let role_str = match msg.role {
                    MessageRole::System => "system",
                    MessageRole::Developer => "developer",
                    MessageRole::User => "user",
                    _ => unreachable!(),
                };
                let mut content_parts: Vec<Value> = Vec::new();
                let mut inline_tool_results: Vec<&ToolResultBlock> = Vec::new();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } => {
                            content_parts.push(json!({ "type": "input_text", "text": text }));
                        }
                        ContentBlock::Reasoning { .. } | ContentBlock::ToolCall(_) => {
                            // Never downgrade reasoning or encrypted/signed payloads to plain text.
                            // Non-assistant messages do not emit function_call items.
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            content_parts.push(encode_image_part(
                                blob_ref,
                                media_type,
                                options,
                                &mut input.native_images,
                            )?);
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[artifact: {display_label} ({media_type})]"),
                            }));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            content_parts.push(json!({
                                "type": "input_text",
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ToolResult(result) => {
                            inline_tool_results.push(result);
                        }
                    }
                }

                if !content_parts.is_empty() {
                    input.items.push(json!({
                        "type": "message",
                        "role": role_str,
                        "content": content_parts,
                    }));
                }
                if !inline_tool_results.is_empty() {
                    emit_ordered_tool_results(
                        &inline_tool_results,
                        call_id_by_logical,
                        &expected_call_order,
                        options,
                        input,
                    )?;
                }
                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let mut segment = AssistantSegment::default();

                for block in &msg.content {
                    match block {
                        ContentBlock::Text { text } if !text.is_empty() => segment.push_text(text),
                        ContentBlock::Reasoning { signature, .. } => {
                            // RFC-0001 §4.4 Slot 1 & Scenario 12:
                            // Never serialize encrypted/signed reasoning payloads as plain text!
                            // Only the stored item with this signature is sent.
                            if let Some(item_json) = signature
                                .as_ref()
                                .and_then(|signature| reasoning_items.get(signature))
                            {
                                segment.push_reasoning(item_json, input)?;
                            }
                        }
                        ContentBlock::ToolCall(spec) => {
                            if spec.execution_owner == ExecutionOwner::Host {
                                segment.push_function_call(spec, call_id_by_logical)?;
                            } else {
                                segment.skip_output();
                            }
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            segment.push_text(&format!("[redacted: {reason}]"));
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display_label = label.as_deref().unwrap_or(blob_ref.as_str());
                            segment
                                .push_text(&format!("[artifact: {display_label} ({media_type})]"));
                        }
                        ContentBlock::Text { .. }
                        | ContentBlock::ImageRef { .. }
                        | ContentBlock::ToolResult(_) => {}
                    }
                }
                segment.write_to(input)?;

                idx += 1;
            }

            MessageRole::Tool => {
                // Group contiguous Tool messages so results arriving out-of-order across parallel
                // executions are emitted strictly in canonical call order matched by ProviderCallId.
                let mut grouped_results: Vec<&ToolResultBlock> = Vec::new();
                while let Some(tool_message) = messages
                    .get(idx)
                    .filter(|next| next.role == MessageRole::Tool)
                {
                    for block in &tool_message.content {
                        if let ContentBlock::ToolResult(result) = block {
                            grouped_results.push(result);
                        }
                    }
                    idx += 1;
                }
                emit_ordered_tool_results(
                    &grouped_results,
                    call_id_by_logical,
                    &expected_call_order,
                    options,
                    input,
                )?;
                expected_call_order.clear();
            }
        }
    }

    Ok(())
}

fn emit_ordered_tool_results(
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
