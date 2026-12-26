//! [`OpenAiResponsesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R19, B4, B5, Scenarios 2 & 12).

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    CacheRetention, ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId,
    ModelRequestOptions, ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope,
    ProviderRequestPlan, ProviderTurnResult, RedirectPolicy, ReplayMode, ServiceTier,
};
use oms_provider_support::{
    ImageDetail, ImagePayloadResolver, ProjectionOutline, RetryPolicy, StreamHealConfig,
    ThinkingLoopConfig, estimate_plan_tokens,
    retry::{PreDeltaAttemptOutcome, PreDeltaRetryError, execute_pre_delta_with_retry},
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

use crate::{
    compaction::{
        EncodedResponsesCompactionRequest, ResponsesCompactionOptions, ResponsesCompactionResult,
        encode_responses_compaction_request, parse_responses_compaction_response,
        validate_compaction_token,
    },
    config::{
        Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator, OpenAiResponsesConfig,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedResponsesRequest, RequestReplayStrategy,
        effective_model, encode_responses_request_with_options,
    },
    error::OpenAiError,
    parse::{ContinuationPolicy, ERROR_FORMAT, ParseContext, parse_response},
    quota::{OpenAiQuotaFetcher, ProviderQuotaSnapshot},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    retry::{
        EventGate, PendingTurnCommit, RetrySleeper, TokioRetrySleeper, Turn, TurnAckTracker,
        classify_turn_completion, map_retry_error, run_pre_delta_turn, send_and_classify_http,
    },
    stream_guard::StreamGuardConfig,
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
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    image_detail: Option<ImageDetail>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    stream_guard: StreamGuardConfig,
    last_quota: Mutex<Option<ProviderQuotaSnapshot>>,
    cancel_signal: CancelSignal,
    retry_sleeper: Arc<dyn RetrySleeper>,
    /// The server refused to return encrypted reasoning, so later requests do not ask for it.
    no_encrypted_reasoning: AtomicBool,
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
            image_resolver: None,
            image_detail: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            stream_guard: StreamGuardConfig::default(),
            last_quota: Mutex::new(None),
            cancel_signal: CancelSignal::never(),
            retry_sleeper: Arc::new(TokioRetrySleeper),
            no_encrypted_reasoning: AtomicBool::new(false),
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

    /// Supply an optional [`ImagePayloadResolver`] to resolve canonical
    /// [`oms_contracts::ContentBlock::ImageRef`] blocks into inline `input_image` data URIs.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Supply an optional default [`ImageDetail`] hint forwarded on encoded inline images.
    pub const fn with_image_detail(mut self, detail: ImageDetail) -> Self {
        self.image_detail = Some(detail);
        self
    }

    /// Override the pre-delta [`RetryPolicy`].
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Supply a cooperative [`CancelSignal`] raced against pre-delta retry waits.
    pub fn with_cancel_signal(mut self, cancel_signal: CancelSignal) -> Self {
        self.cancel_signal = cancel_signal;
        self
    }

    /// Supply a custom [`RetrySleeper`] (defaults to [`TokioRetrySleeper`]).
    pub fn with_retry_sleeper(mut self, sleeper: Arc<dyn RetrySleeper>) -> Self {
        self.retry_sleeper = sleeper;
        self
    }

    /// Supply the store for replay payloads, such as encrypted reasoning items. The default store
    /// is in memory.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
    }

    /// Configure the streaming markup healer and thinking-loop detector guard.
    pub const fn with_stream_guard(mut self, guard: StreamGuardConfig) -> Self {
        self.stream_guard = guard;
        self
    }

    /// Override [`StreamHealConfig`] on the active stream guard (`None` disables markup healing).
    pub const fn with_stream_heal_config(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_guard.stream_heal = config;
        self
    }

    /// Override [`ThinkingLoopConfig`] on the active stream guard (`None` disables loop detection).
    pub const fn with_thinking_loop_config(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.stream_guard.thinking_loop = config;
        self
    }

    /// Override the default [`ServiceTier`] applied to Responses turns.
    pub const fn with_service_tier(mut self, service_tier: ServiceTier) -> Self {
        self.config.service_tier = service_tier;
        self
    }

    /// Override the default [`CacheRetention`] applied to Responses turns.
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.config.cache_retention = cache_retention;
        self
    }

    /// Return the latest [`ProviderQuotaSnapshot`] captured from HTTP `x-ratelimit-*` response
    /// headers, if any.
    pub fn last_quota_snapshot(&self) -> Option<ProviderQuotaSnapshot> {
        self.last_quota
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn record_response_quota_headers(&self, headers: &BTreeMap<String, String>, status: u16) {
        if let Some(snapshot) = OpenAiQuotaFetcher::parse_rate_limit_headers(
            headers,
            self.clock.now_unix_ms(),
            Some(status),
        ) {
            *self
                .last_quota
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(snapshot);
        }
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
        self.build_http_request_with_epochs(encoded, plan, self.epoch_provider.current_epochs())
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedResponsesRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        let body_bytes = encoded.body_bytes()?;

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

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.endpoint_url.clone(),
            headers,
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded `OpenAI` Responses remote
    /// compaction (`/v1/responses/compact`) call.
    ///
    /// Strictly enforces [`RedirectPolicy::DenyAll`] and passes ONLY the opaque
    /// [`OpenAiResponsesConfig::secret_handle`] to the host broker (`R19`, `B5`).
    pub fn build_compaction_http_request(
        &self,
        encoded: &EncodedResponsesCompactionRequest,
        plan: &ProviderRequestPlan,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.build_compaction_http_request_with_epochs(
            encoded,
            plan,
            self.epoch_provider.current_epochs(),
        )
    }

    fn build_compaction_http_request_with_epochs(
        &self,
        encoded: &EncodedResponsesCompactionRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.config.validate()?;
        let body_bytes = encoded.body_bytes()?;

        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if let Some(ref routing_key) = plan.cache_routing_key {
            headers.insert(
                "x-oms-prompt-cache-key".to_owned(),
                routing_key.as_str().to_owned(),
            );
        }
        if let Some(ref operation_id) = encoded.operation_id {
            let validated = validate_compaction_token("operation_id", operation_id)?;
            headers.insert("x-client-request-id".to_owned(), validated);
        }

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: self.config.effective_compact_endpoint(),
            headers,
            body: body_bytes,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Execute an `OpenAI` Responses remote compaction (`/v1/responses/compact`) call over the
    /// brokered [`HttpCredentialBroker`] with [`RedirectPolicy::DenyAll`] and bounded transient
    /// HTTP retry, persisting the resulting [`ReplayMode::NativeCompaction`] attachment into
    /// [`ReplayPayloadStore`].
    pub async fn compact_remote(
        &self,
        plan: &ProviderRequestPlan,
        compaction_options: &ResponsesCompactionOptions,
    ) -> Result<ResponsesCompactionResult, OpenAiError> {
        let connection_epoch = self.connection_epoch();
        let epochs = self.epoch_provider.current_epochs();
        let omit_reasoning = self.no_encrypted_reasoning.load(Ordering::Relaxed);
        let request = AsyncMutex::new(CompactionRequest {
            encoded: self.encode_compaction(
                plan,
                compaction_options,
                connection_epoch,
                omit_reasoning,
            )?,
            omit_reasoning,
        });
        let policy = self.config.retry_policy;

        execute_pre_delta_with_retry(
            &policy,
            &self.cancel_signal,
            self.clock.as_ref(),
            |delay| self.retry_sleeper.sleep(delay),
            |_attempt_num| {
                self.send_compaction_fallback_attempt(
                    &request,
                    plan,
                    compaction_options,
                    connection_epoch,
                    epochs,
                )
            },
        )
        .await
        .map_err(map_retry_error)
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let compat_key = self
            .config
            .compatibility_key_for(effective_model(&self.config, plan));

        let mut outline = ProjectionOutline::new(&plan.messages);
        // Protect compatible NativeCompaction ReplayAttachments. A SignedBlock attachment covers
        // the whole input of its turn, and its reasoning is only sent with the assistant message
        // that it belongs to, so it does not keep any message from compaction.
        outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
            att.compatibility_key == compat_key && att.replay_mode == ReplayMode::NativeCompaction
        }));
        outline.mark_exchange_ends();
        if let Some(continuation) = &plan.continuation {
            outline.mark_acknowledged_prefix(&continuation.acknowledged_input);
        }
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "forbid_plaintext_downgrade_of_signed_payloads",
                "fallback_full_history_without_previous_response_id_on_invalidation",
            ],
            estimate_plan_tokens(plan, self.config.instructions_override.as_deref(), true),
        )
    }

    /// Execute a streaming provider turn returning the strongly typed [`OpenAiError`].
    ///
    /// Events are sent as the response arrives. Pre-delta transient HTTP and benign
    /// empty-completion failures are retried according to [`OpenAiResponsesConfig::retry_policy`].
    /// When the server lost the response that the plan continues, the full history is sent once
    /// instead (RFC-0001 Scenario 12). When it refuses encrypted reasoning, the request is sent
    /// once more without it. All requests of the turn share one retry budget.
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with additive [`ModelRequestOptions`] (service tier,
    /// cache retention, sampling controls), returning the strongly typed [`OpenAiError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        request_options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        request_options.validate()?;
        let turn = Turn {
            plan: &plan,
            request_options: &request_options,
            connection_epoch: self.connection_epoch(),
            epochs: self.epoch_provider.current_epochs(),
            event_tx: &event_tx,
        };
        let refused = Refused {
            reasoning: self.no_encrypted_reasoning.load(Ordering::Relaxed),
            ..Refused::default()
        };
        let request = AsyncMutex::new(TurnRequest {
            encoded: self.encode_turn(&turn, refused)?,
            refused,
        });

        let result = run_pre_delta_turn(
            &self.config.retry_policy,
            &self.cancel_signal,
            self.clock.as_ref(),
            self.retry_sleeper.as_ref(),
            &event_tx,
            |_attempt_num, ack_tracker| self.send_turn_attempt(&turn, &request, ack_tracker),
        )
        .await?;

        if request.into_inner().refused.include {
            self.no_encrypted_reasoning.store(true, Ordering::Relaxed);
        }
        Ok(result)
    }

    fn encode_turn(
        &self,
        turn: &Turn<'_>,
        refused: Refused,
    ) -> Result<EncodedResponsesRequest, OpenAiError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(turn.connection_epoch)
            .with_request_options(turn.request_options)
            .with_replay_store(self.replay_store.as_ref())
            .with_omit_encrypted_reasoning(refused.reasoning)
            .with_force_full_history_fallback(refused.continuation);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(resolver) = &self.image_resolver {
            options = options.with_image_resolver(resolver.as_ref());
        }
        if let Some(detail) = self.image_detail {
            options = options.with_image_detail(detail);
        }
        encode_responses_request_with_options(&self.config, turn.plan, &options)
    }

    /// Run one attempt of the retry policy.
    ///
    /// When the server refuses a part of the request, the request without it is sent inside the
    /// same attempt. A second run of the retry policy would start with a new budget.
    async fn send_turn_attempt(
        &self,
        turn: &Turn<'_>,
        request: &AsyncMutex<TurnRequest>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError> {
        // Attempts run one after another, so nothing else waits for this lock.
        let mut request = request.lock().await;
        let TurnRequest { encoded, refused } = &mut *request;
        let emitted_any_delta = AtomicBool::new(false);

        loop {
            let outcome = self
                .send_encoded_attempt(encoded, turn, ack_tracker.clone(), &emitted_any_delta)
                .await;
            let (PreDeltaAttemptOutcome::FatalError(error)
            | PreDeltaAttemptOutcome::RetryableError { error, .. }) = &outcome
            else {
                return outcome;
            };

            // RFC-0001 R9/R13: Never replay once any observable assistant delta has been emitted
            // downstream (e.g., an in-band `response.failed` / `error` after live output deltas).
            if emitted_any_delta.load(Ordering::Acquire) || !refused.note(encoded, error) {
                return outcome;
            }

            if self.cancel_signal.is_cancelled() {
                return PreDeltaAttemptOutcome::FatalError(map_retry_error(
                    PreDeltaRetryError::Cancelled,
                ));
            }

            *encoded = match self.encode_turn(turn, *refused) {
                Ok(next) => next,
                Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
            };
        }
    }

    async fn send_encoded_attempt(
        &self,
        encoded: &EncodedResponsesRequest,
        turn: &Turn<'_>,
        ack_tracker: TurnAckTracker,
        emitted_any_delta: &AtomicBool,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError> {
        let http_req = match self.build_http_request_with_epochs(encoded, turn.plan, turn.epochs) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let body = match send_and_classify_http(
            self.http_broker.as_ref(),
            http_req,
            &ERROR_FORMAT,
            self.clock.now_unix_ms(),
            |headers, status| self.record_response_quota_headers(headers, status),
        )
        .await
        {
            Ok(body) => body,
            Err(outcome) => return outcome,
        };
        let continuation_policy = if self.config.store_responses == Some(false) {
            ContinuationPolicy::Disabled
        } else {
            ContinuationPolicy::Enabled {
                ttl_ms: self.config.continuation_ttl_ms,
            }
        };
        let parse_ctx = ParseContext {
            connection_epoch: turn.connection_epoch,
            turn_id: turn.plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            delivered_injection_ids: encoded.delivered_injection_ids.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_policy,
        };
        let mut gate = EventGate::pre_delta_with_ack(turn.event_tx, ack_tracker);
        let parsed = parse_response(
            body,
            &parse_ctx,
            &self.logical_call_ids,
            &mut gate,
            self.replay_store.as_ref(),
            self.stream_guard,
        )
        .await;
        if gate.emitted_any_delta() {
            emitted_any_delta.store(true, Ordering::Release);
        }
        match parsed {
            Ok(result) => classify_turn_completion(result, gate),
            // Once HTTP 200 has arrived, transport errors must not trigger another attempt.
            Err(error) => PreDeltaAttemptOutcome::FatalError(error),
        }
    }

    fn encode_compaction(
        &self,
        plan: &ProviderRequestPlan,
        compaction_options: &ResponsesCompactionOptions,
        connection_epoch: ConnectionEpoch,
        omit_reasoning: bool,
    ) -> Result<EncodedResponsesCompactionRequest, OpenAiError> {
        let mut options = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(connection_epoch)
            .with_replay_store(self.replay_store.as_ref())
            .with_omit_encrypted_reasoning(omit_reasoning);
        if let Some(resolver) = &self.contribution_resolver {
            options = options.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(resolver) = &self.image_resolver {
            options = options.with_image_resolver(resolver.as_ref());
        }
        if let Some(detail) = self.image_detail {
            options = options.with_image_detail(detail);
        }
        encode_responses_compaction_request(&self.config, plan, &options, compaction_options)
    }

    async fn send_compaction_fallback_attempt(
        &self,
        request: &AsyncMutex<CompactionRequest>,
        plan: &ProviderRequestPlan,
        compaction_options: &ResponsesCompactionOptions,
        connection_epoch: ConnectionEpoch,
        epochs: EpochSnapshot,
    ) -> PreDeltaAttemptOutcome<ResponsesCompactionResult, OpenAiError> {
        let mut request = request.lock().await;
        loop {
            let outcome = self
                .send_compaction_attempt(&request.encoded, plan, epochs)
                .await;
            let (PreDeltaAttemptOutcome::FatalError(error)
            | PreDeltaAttemptOutcome::RetryableError { error, .. }) = &outcome
            else {
                return outcome;
            };
            if request.omit_reasoning
                || !request.encoded.uses_encrypted_reasoning()
                || !error.is_rejected_reasoning()
            {
                return outcome;
            }
            if self.cancel_signal.is_cancelled() {
                return PreDeltaAttemptOutcome::FatalError(map_retry_error(
                    PreDeltaRetryError::Cancelled,
                ));
            }
            request.omit_reasoning = true;
            request.encoded =
                match self.encode_compaction(plan, compaction_options, connection_epoch, true) {
                    Ok(encoded) => encoded,
                    Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
                };
        }
    }

    async fn send_compaction_attempt(
        &self,
        encoded: &EncodedResponsesCompactionRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
    ) -> PreDeltaAttemptOutcome<ResponsesCompactionResult, OpenAiError> {
        let http_req = match self.build_compaction_http_request_with_epochs(encoded, plan, epochs) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let body = match send_and_classify_http(
            self.http_broker.as_ref(),
            http_req,
            &ERROR_FORMAT,
            self.clock.now_unix_ms(),
            |headers, status| self.record_response_quota_headers(headers, status),
        )
        .await
        {
            Ok(body) => body,
            Err(outcome) => return outcome,
        };
        let bytes = match body.read_to_end().await {
            Ok(bytes) => bytes,
            // HTTP 200 has already been received; do not re-send a compaction request.
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(OpenAiError::Broker(sdk_err));
            }
        };
        match parse_responses_compaction_response(
            &bytes,
            plan.turn_id,
            encoded,
            Some(self.replay_store.as_ref()),
        ) {
            Ok(result) => PreDeltaAttemptOutcome::Completed(result),
            Err(error) => PreDeltaAttemptOutcome::FatalError(error),
        }
    }
}

/// The next request of a turn.
struct TurnRequest {
    encoded: EncodedResponsesRequest,
    refused: Refused,
}

struct CompactionRequest {
    encoded: EncodedResponsesCompactionRequest,
    omit_reasoning: bool,
}

/// The parts of a request that the server refused, so that the next request leaves them out.
#[derive(Debug, Clone, Copy, Default)]
struct Refused {
    /// The server lost the response that the request continued.
    continuation: bool,
    /// The server refused stored encrypted reasoning, or the wish to get some.
    reasoning: bool,
    /// The request had no stored reasoning, so the server refused the wish to get some.
    include: bool,
}

impl Refused {
    /// Note the part of `encoded` that `error` refuses. Returns `false` when there is none.
    ///
    /// Each case changes the next request so that the case cannot occur again.
    fn note(&mut self, encoded: &EncodedResponsesRequest, error: &OpenAiError) -> bool {
        if encoded.strategy == RequestReplayStrategy::Continuation && error.is_lost_response() {
            self.continuation = true;
            return true;
        }

        if encoded.uses_encrypted_reasoning() && error.is_rejected_reasoning() {
            self.reasoning = true;
            self.include = !encoded.has_encrypted_reasoning_input;
            return true;
        }

        false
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

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
