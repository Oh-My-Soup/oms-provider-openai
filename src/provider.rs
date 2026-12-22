//! [`OpenAiResponsesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5, Scenarios 2 & 12).

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, ContentBlock, ExecutionOwner, HttpBrokerRequest, LogicalCallId, MessageRole,
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult, ReplayMode,
    SpanRange,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde_json::Value;
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, OpenAiResponsesConfig, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedResponsesRequest,
        encode_responses_request_with_options,
    },
    error::OpenAiError,
    parse::{ParseContext, is_sse_response, parse_responses_body, parse_responses_stream},
};

/// `OpenAI` Responses API provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or bearer tokens.
/// - NEVER emits an `authorization` header directly; delegates credential injection to the
///   host broker with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
pub struct OpenAiResponsesProvider {
    config: OpenAiResponsesConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

impl OpenAiResponsesProvider {
    /// Construct a validated [`OpenAiResponsesProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: OpenAiResponsesConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, OpenAiError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            logical_call_ids: LogicalCallIdAllocator::default(),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s
    /// stored outside `CanonicalMessage` bodies.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Override the initial [`ConnectionEpoch`] stamped on produced continuations.
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID (e.g., on resume).
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &OpenAiResponsesConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Increment the active [`ConnectionEpoch`] using checked non-wrapping arithmetic,
    /// invalidating any ephemeral continuations tied to earlier connection epochs.
    pub fn bump_connection_epoch(&self) -> Result<ConnectionEpoch, OpenAiError> {
        let mut current = self.connection_epoch.load(Ordering::Acquire);
        loop {
            let next = current
                .checked_add(1)
                .ok_or_else(|| OpenAiError::IdOverflow("connection_epoch overflow".to_owned()))?;
            match self.connection_epoch.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(ConnectionEpoch::new(next)),
                Err(observed) => current = observed,
            }
        }
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded `OpenAI` Responses request.
    ///
    /// Strictly passes [`OpenAiResponsesConfig::secret_handle`] to the host broker and
    /// NEVER embeds raw credentials in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        let body_bytes = serde_json::to_vec(&encoded.body)
            .map_err(|error| OpenAiError::Json(error.to_string()))?;

        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            if self.config.stream {
                "text/event-stream, application/json".to_owned()
            } else {
                "application/json".to_owned()
            },
        );
        if let Some(ref routing_key) = plan.cache_routing_key {
            headers.insert(
                "x-oms-prompt-cache-key".to_owned(),
                routing_key.as_str().to_owned(),
            );
        }

        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers,
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let messages = &plan.messages;
        let compat_key = self.config.compatibility_key();

        // 1. Identify atomic `(tool_call, tool_result)` exchange groups.
        let mut atomic_exchange_groups: Vec<Vec<u64>> = Vec::new();
        let mut entry_to_group_idx: HashMap<u64, usize> = HashMap::new();
        let mut call_logical_to_group: HashMap<LogicalCallId, usize> = HashMap::new();
        let mut call_native_to_group: HashMap<String, usize> = HashMap::new();

        for msg in messages {
            if msg.role == MessageRole::Assistant {
                let host_calls: Vec<_> = msg
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::ToolCall(spec)
                            if spec.execution_owner == ExecutionOwner::Host =>
                        {
                            Some(spec)
                        }
                        _ => None,
                    })
                    .collect();

                if !host_calls.is_empty() {
                    let group_idx = atomic_exchange_groups.len();
                    atomic_exchange_groups.push(vec![msg.entry_id]);
                    entry_to_group_idx.insert(msg.entry_id, group_idx);
                    for spec in host_calls {
                        call_logical_to_group.insert(spec.logical_call_id, group_idx);
                        if let Some(ref native_id) = spec.provider_call_id {
                            call_native_to_group.insert(native_id.as_str().to_owned(), group_idx);
                        }
                    }
                }
            } else {
                // Attach any message carrying matching ToolResult blocks to its parent call's atomic group.
                let mut matched_groups: BTreeSet<usize> = BTreeSet::new();
                for block in &msg.content {
                    if let ContentBlock::ToolResult(res) = block {
                        if let Some(&g_idx) = call_logical_to_group.get(&res.logical_call_id) {
                            matched_groups.insert(g_idx);
                        } else if let Some(ref native_id) = res.provider_call_id {
                            if let Some(&g_idx) = call_native_to_group.get(native_id.as_str()) {
                                matched_groups.insert(g_idx);
                            }
                        }
                    }
                }
                for g_idx in matched_groups {
                    if let Some(group) = atomic_exchange_groups.get_mut(g_idx) {
                        if !group.contains(&msg.entry_id) {
                            group.push(msg.entry_id);
                        }
                        entry_to_group_idx.insert(msg.entry_id, g_idx);
                    }
                }
            }
        }

        // 2. Protected spans: leading System/Developer prefix + signed/native-compaction
        //    attachments + active tail exchange.
        let mut protected_spans: Vec<SpanRange> = Vec::new();
        let mut protected_indices: HashSet<usize> = HashSet::new();

        let mut leading_sys_end: Option<usize> = None;
        for (idx, msg) in messages.iter().enumerate() {
            if matches!(msg.role, MessageRole::System | MessageRole::Developer) {
                leading_sys_end = Some(idx);
                protected_indices.insert(idx);
            } else {
                break;
            }
        }
        if let (Some(first), Some(last)) = (
            messages.first(),
            leading_sys_end.and_then(|end_idx| messages.get(end_idx)),
        ) {
            protected_spans.push(SpanRange {
                start_entry: first.entry_id,
                end_entry: last.entry_id,
            });
        }

        // Protect compatible SignedBlock / NativeCompaction ReplayAttachments.
        let entry_to_index: HashMap<u64, usize> = messages
            .iter()
            .enumerate()
            .map(|(i, message)| (message.entry_id, i))
            .collect();

        for att in &plan.replay_attachments {
            if att.compatibility_key == compat_key
                && matches!(
                    att.replay_mode,
                    ReplayMode::SignedBlock | ReplayMode::NativeCompaction
                )
            {
                if let (Some(&first), Some(&last)) =
                    (att.covered_entries.first(), att.covered_entries.last())
                {
                    protected_spans.push(SpanRange {
                        start_entry: first,
                        end_entry: last,
                    });
                    for entry_id in &att.covered_entries {
                        if let Some(&idx) = entry_to_index.get(entry_id) {
                            protected_indices.insert(idx);
                        }
                    }
                }
            }
        }

        // Protect the trailing active exchange (last message and its atomic group, if any).
        if let Some(last_msg) = messages.last() {
            if let Some(&g_idx) = entry_to_group_idx.get(&last_msg.entry_id) {
                if let Some(group) = atomic_exchange_groups.get(g_idx) {
                    if let (Some(&first), Some(&last)) = (group.first(), group.last()) {
                        let span = SpanRange {
                            start_entry: first,
                            end_entry: last,
                        };
                        if !protected_spans.contains(&span) {
                            protected_spans.push(span);
                        }
                        for entry_id in group {
                            if let Some(&idx) = entry_to_index.get(entry_id) {
                                protected_indices.insert(idx);
                            }
                        }
                    }
                }
            } else {
                let last_idx = messages.len() - 1;
                if !protected_indices.contains(&last_idx) {
                    protected_indices.insert(last_idx);
                    protected_spans.push(SpanRange {
                        start_entry: last_msg.entry_id,
                        end_entry: last_msg.entry_id,
                    });
                }
            }
        }

        // 3. Warm prefix boundaries & cacheable block positions.
        let mut warm_boundaries: BTreeSet<u32> = BTreeSet::new();
        let mut cacheable_positions: BTreeSet<u32> = BTreeSet::new();

        if let Some(end_idx) = leading_sys_end {
            let pos = u32::try_from(end_idx).unwrap_or(u32::MAX);
            warm_boundaries.insert(pos);
            cacheable_positions.insert(pos);
        }

        // Mark ends of completed atomic exchange groups and assistant turns as warm prefix boundaries.
        for group in &atomic_exchange_groups {
            if let Some(last_entry_id) = group.last() {
                if let Some(&idx) = entry_to_index.get(last_entry_id) {
                    let pos = u32::try_from(idx).unwrap_or(u32::MAX);
                    warm_boundaries.insert(pos);
                    cacheable_positions.insert(pos);
                }
            }
        }
        for (idx, msg) in messages.iter().enumerate() {
            if msg.role == MessageRole::Assistant && !entry_to_group_idx.contains_key(&msg.entry_id)
            {
                let pos = u32::try_from(idx).unwrap_or(u32::MAX);
                warm_boundaries.insert(pos);
                cacheable_positions.insert(pos);
            }
        }
        // Mark acknowledged continuation prefix boundary as a warm prefix boundary.
        if let Some(ref cont) = plan.continuation {
            if !cont.acknowledged_input.is_empty()
                && cont.acknowledged_input.len() <= messages.len()
            {
                let is_prefix = cont
                    .acknowledged_input
                    .iter()
                    .zip(messages)
                    .all(|(id, message)| message.entry_id == *id);
                if is_prefix {
                    let pos = u32::try_from(cont.acknowledged_input.len() - 1).unwrap_or(u32::MAX);
                    warm_boundaries.insert(pos);
                    cacheable_positions.insert(pos);
                }
            }
        }

        // 4. Permitted rewrite regions: contiguous unprotected spans respecting atomic exchange groups.
        let mut permitted_rewrite_regions: Vec<SpanRange> = Vec::new();
        let mut region_start: Option<u64> = None;
        let mut region_end: Option<u64> = None;

        for (idx, msg) in messages.iter().enumerate() {
            if protected_indices.contains(&idx) {
                if let (Some(start_entry), Some(end_entry)) =
                    (region_start.take(), region_end.take())
                {
                    permitted_rewrite_regions.push(SpanRange {
                        start_entry,
                        end_entry,
                    });
                }
            } else {
                if region_start.is_none() {
                    region_start = Some(msg.entry_id);
                }
                region_end = Some(msg.entry_id);
            }
        }
        if let (Some(start_entry), Some(end_entry)) = (region_start, region_end) {
            permitted_rewrite_regions.push(SpanRange {
                start_entry,
                end_entry,
            });
        }

        // 5. Deterministic approximate input token cost estimate (~4 bytes/token).
        let estimated_input_cost = estimate_plan_token_cost(&self.config, plan);

        ProjectionConstraints {
            protected_spans,
            atomic_exchange_groups,
            cacheable_block_positions: cacheable_positions.into_iter().collect(),
            warm_prefix_boundaries: warm_boundaries.into_iter().collect(),
            permitted_rewrite_regions,
            native_replay_requirements: vec![
                "preserve_atomic_tool_call_result_pairs".to_owned(),
                "require_unique_non_empty_native_call_ids".to_owned(),
                "forbid_plaintext_downgrade_of_signed_payloads".to_owned(),
                "fallback_full_history_without_previous_response_id_on_invalidation".to_owned(),
            ],
            estimated_input_cost,
        }
    }

    /// Execute a streaming provider turn returning the strongly typed [`OpenAiError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        let now_unix_ms = self.clock.now_unix_ms();
        let conn_epoch = self.connection_epoch();

        let mut encode_opts = EncodeOptions::new(now_unix_ms).with_connection_epoch(conn_epoch);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }

        let encoded = encode_responses_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded, &plan)?;

        let http_resp = self
            .http_broker
            .execute_http(http_req)
            .await
            .map_err(OpenAiError::Broker)?;

        if !(200..300).contains(&http_resp.status) {
            let (provider_code, body_excerpt) = parse_http_error_excerpt(&http_resp.body);
            return Err(OpenAiError::HttpStatus {
                status: http_resp.status,
                provider_code,
                body_excerpt,
            });
        }

        let parse_ctx = ParseContext {
            connection_epoch: conn_epoch,
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries,
            base_projection_digest: encoded.next_projection_digest,
            compatibility_key: encoded.compatibility_key,
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: self.config.continuation_ttl_ms,
        };

        if is_sse_response(&http_resp.headers, &http_resp.body) {
            parse_responses_stream(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
            )
            .await
        } else {
            parse_responses_body(
                &http_resp.body,
                &parse_ctx,
                &self.logical_call_ids,
                &event_tx,
            )
            .await
        }
    }
}

#[async_trait]
impl Provider for OpenAiResponsesProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_MODULE_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }
}

fn estimate_plan_token_cost(config: &OpenAiResponsesConfig, plan: &ProviderRequestPlan) -> u64 {
    let mut total_bytes: u64 = 0;

    if let Some(ref instr) = config.instructions_override {
        total_bytes = total_bytes.saturating_add(instr.len() as u64);
    }

    for msg in &plan.messages {
        for block in &msg.content {
            match block {
                ContentBlock::Text { text } | ContentBlock::Reasoning { text, .. } => {
                    total_bytes = total_bytes.saturating_add(text.len() as u64);
                }
                ContentBlock::ToolCall(spec) => {
                    total_bytes = total_bytes.saturating_add(spec.tool_name.len() as u64);
                    if let Ok(serialized) = serde_json::to_string(&spec.arguments_json) {
                        total_bytes = total_bytes.saturating_add(serialized.len() as u64);
                    }
                }
                ContentBlock::ToolResult(res) => {
                    total_bytes = total_bytes.saturating_add(res.tool_name.len() as u64);
                    if let Ok(serialized) = serde_json::to_string(&res.outcome) {
                        total_bytes = total_bytes.saturating_add(serialized.len() as u64);
                    }
                }
                ContentBlock::ImageRef { media_type, .. } => {
                    total_bytes = total_bytes.saturating_add(media_type.len() as u64 + 64);
                }
                ContentBlock::ArtifactRef {
                    media_type, label, ..
                } => {
                    total_bytes = total_bytes.saturating_add(media_type.len() as u64);
                    if let Some(label_text) = label {
                        total_bytes = total_bytes.saturating_add(label_text.len() as u64);
                    }
                }
                ContentBlock::Redacted { reason, .. } => {
                    total_bytes = total_bytes.saturating_add(reason.len() as u64);
                }
            }
        }
    }

    for tool in &plan.tools {
        total_bytes = total_bytes
            .saturating_add(tool.tool_id.len() as u64)
            .saturating_add(tool.description.len() as u64);
        if let Ok(serialized) = serde_json::to_string(&tool.input_schema_json) {
            total_bytes = total_bytes.saturating_add(serialized.len() as u64);
        }
    }

    total_bytes.saturating_add(3) / 4
}

fn parse_http_error_excerpt(body: &[u8]) -> (Option<String>, String) {
    const MAX_JSON_ERROR_BYTES: usize = 256 * 1024;
    if body.len() <= MAX_JSON_ERROR_BYTES {
        if let Ok(val) = serde_json::from_slice::<Value>(body) {
            if let Some(err) = val.get("error") {
                let code = err
                    .get("code")
                    .and_then(Value::as_str)
                    .map(|code| crate::error::scrub_and_truncate_excerpt(code, 128));
                if let Some(msg) = err.get("message").and_then(Value::as_str) {
                    return (code, crate::error::scrub_and_truncate_excerpt(msg, 512));
                }
            }
        }
    }
    let slice = body.chunks(8 * 1024).next().unwrap_or_default();
    let text = String::from_utf8_lossy(slice);
    (
        None,
        crate::error::scrub_and_truncate_excerpt(text.trim(), 512),
    )
}
