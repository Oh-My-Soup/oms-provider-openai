//! [`CodexResponsesProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1) over
//! [`oms_sdk::HttpCredentialBroker`] for the `OpenAI` Codex `ChatGPT` `OAuth` backend
//! (RFC-0001 §4.3, §4.4 Slot 1, R19).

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
    ImageDetail, ImagePayloadResolver, ProjectionOutline, ResponseBody, RetryPolicy,
    StreamHealConfig, ThinkingLoopConfig, estimate_plan_tokens,
    retry::{PreDeltaAttemptOutcome, PreDeltaRetryError, execute_pre_delta_with_retry},
};
use oms_sdk::{CancelSignal, ContributionResolver, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::{Mutex as AsyncMutex, mpsc};

use super::{
    CodexAttestationProvider, codex_headers,
    compaction::{
        CodexCompactionOptions, CodexCompactionResult, EncodedCodexCompactionRequest,
        encode_codex_compaction_request, parse_codex_compaction_response,
    },
    config::{CodexResponsesConfig, validate_codex_routing_hint, validate_header_token},
    transform::{
        EncodedCodexRequest, effective_codex_model, encode_codex_responses_request_internal,
    },
    validate_attestation_value,
};
use crate::{
    config::{
        Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::EncodeOptions,
    error::OpenAiError,
    parse::{ERROR_FORMAT, ParseContext, parse_response},
    quota::{OpenAiQuotaFetcher, ProviderQuotaSnapshot},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    retry::{
        EventGate, PendingTurnCommit, RetrySleeper, TokioRetrySleeper, Turn, TurnAckTracker,
        classify_http_error_outcome, classify_pre_response_error, classify_turn_completion,
        map_retry_error, run_pre_delta_turn,
    },
    stream_guard::StreamGuardConfig,
};

/// `OpenAI` Codex (`ChatGPT` `OAuth`) Responses API provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw `OAuth` access or refresh tokens.
/// - NEVER emits an `authorization` or `x-api-key` header directly; delegates bearer token
///   injection to the host broker with explicit [`oms_contracts::RedirectPolicy`] enforcement
///   (default `DenyAll`).
pub struct CodexResponsesProvider {
    config: CodexResponsesConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    image_detail: Option<ImageDetail>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    stream_guard: StreamGuardConfig,
    last_quota: Mutex<Option<ProviderQuotaSnapshot>>,
    attestation_provider: Option<Arc<dyn CodexAttestationProvider>>,
    cancel_signal: CancelSignal,
    retry_sleeper: Arc<dyn RetrySleeper>,
    connection_epoch: AtomicU64,
    no_encrypted_reasoning: AtomicBool,
    logical_call_ids: LogicalCallIdAllocator,
}

impl CodexResponsesProvider {
    /// Construct a validated [`CodexResponsesProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: CodexResponsesConfig,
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
            attestation_provider: None,
            cancel_signal: CancelSignal::never(),
            retry_sleeper: Arc::new(TokioRetrySleeper),
            connection_epoch: AtomicU64::new(ConnectionEpoch::initial().as_u64()),
            no_encrypted_reasoning: AtomicBool::new(false),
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

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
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

    /// Supply the store for replay payloads (encrypted reasoning and remote compaction items).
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

    /// Override the default [`ServiceTier`] applied to Codex turns.
    pub const fn with_service_tier(mut self, service_tier: ServiceTier) -> Self {
        self.config.service_tier = service_tier;
        self
    }

    /// Override the default [`CacheRetention`] applied to Codex turns.
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.config.cache_retention = cache_retention;
        self
    }

    /// Return the latest [`ProviderQuotaSnapshot`] captured from Codex or `OpenAI` rate-limit
    /// response headers, if any.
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

    /// Supply an optional [`CodexAttestationProvider`] for just-in-time `x-oai-attestation`
    /// headers on `ChatGPT` `OAuth` requests.
    pub fn with_attestation_provider(
        mut self,
        provider: Arc<dyn CodexAttestationProvider>,
    ) -> Self {
        self.attestation_provider = Some(provider);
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

    /// Override the initial [`ConnectionEpoch`].
    pub fn with_connection_epoch(self, epoch: ConnectionEpoch) -> Self {
        self.connection_epoch
            .store(epoch.as_u64(), Ordering::Release);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID.
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub const fn config(&self) -> &CodexResponsesConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Resolve an optional just-in-time `x-oai-attestation` header value.
    ///
    /// Only invokes the configured [`CodexAttestationProvider`] when `chatgpt_account_id` is set,
    /// and validates the returned value fail-closed against control characters and byte limits.
    async fn resolve_attestation(&self) -> Result<Option<String>, OpenAiError> {
        let (Some(account_id), Some(provider)) = (
            self.config.chatgpt_account_id.as_ref(),
            self.attestation_provider.as_ref(),
        ) else {
            return Ok(None);
        };
        let Some(raw_value) = provider.attestation_header(account_id).await? else {
            return Ok(None);
        };
        if raw_value.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
            return Err(OpenAiError::InvalidConfig(
                "x-oai-attestation value must not contain ASCII control characters".to_owned(),
            ));
        }
        if raw_value.trim().is_empty() {
            return Ok(None);
        }
        Ok(Some(validate_attestation_value(&raw_value)?))
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Codex Responses turn.
    ///
    /// Strictly delegates `Authorization: Bearer <oauth-token>` injection to the host broker via
    /// [`CodexResponsesConfig::secret_handle`] and never sets raw credentials in `headers`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedCodexRequest,
        plan: &ProviderRequestPlan,
        attestation: Option<&str>,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.build_http_request_with_epochs(
            encoded,
            plan,
            attestation,
            self.epoch_provider.current_epochs(),
        )
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedCodexRequest,
        plan: &ProviderRequestPlan,
        attestation: Option<&str>,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        let body_bytes = encoded.body_bytes()?;
        let mut headers = self.build_common_codex_headers(
            &encoded.effective_model,
            encoded.service_tier,
            plan,
            attestation,
        )?;
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            "text/event-stream, application/json".to_owned(),
        );

        Ok(self.wrap_broker_request(
            self.config.endpoint_url.clone(),
            headers,
            body_bytes,
            self.config.redirect_policy.clone(),
            epochs,
        ))
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Codex remote compaction
    /// (`/responses/compact`) call.
    ///
    /// Strictly enforces [`RedirectPolicy::DenyAll`] and passes ONLY the opaque
    /// [`CodexResponsesConfig::secret_handle`] to the host broker (`R19`, `B5`).
    pub fn build_compaction_http_request(
        &self,
        encoded: &EncodedCodexCompactionRequest,
        plan: &ProviderRequestPlan,
        attestation: Option<&str>,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.build_compaction_http_request_with_epochs(
            encoded,
            plan,
            attestation,
            self.epoch_provider.current_epochs(),
        )
    }

    fn build_compaction_http_request_with_epochs(
        &self,
        encoded: &EncodedCodexCompactionRequest,
        plan: &ProviderRequestPlan,
        attestation: Option<&str>,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.config.validate()?;
        let body_bytes = encoded.body_bytes()?;
        let mut headers =
            self.build_common_codex_headers(&encoded.effective_model, None, plan, attestation)?;
        if let Some(ref operation_id) = encoded.operation_id {
            validate_header_token("operation_id", operation_id)?;
            headers.insert(
                codex_headers::CLIENT_REQUEST_ID.to_owned(),
                operation_id.trim().to_owned(),
            );
        }
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert("accept".to_owned(), "application/json".to_owned());

        Ok(self.wrap_broker_request(
            self.config.effective_compact_endpoint(),
            headers,
            body_bytes,
            RedirectPolicy::DenyAll,
            epochs,
        ))
    }

    fn build_common_codex_headers(
        &self,
        model: &str,
        service_tier: Option<&str>,
        plan: &ProviderRequestPlan,
        attestation: Option<&str>,
    ) -> Result<BTreeMap<String, String>, OpenAiError> {
        let mut headers = BTreeMap::new();
        headers.insert(
            codex_headers::ORIGINATOR.to_owned(),
            self.config.originator.trim().to_owned(),
        );
        headers.insert(
            codex_headers::VERSION.to_owned(),
            self.config.client_version.trim().to_owned(),
        );
        headers.insert(
            codex_headers::ROUTING_HINT.to_owned(),
            validate_codex_routing_hint(model, service_tier)?,
        );
        if let Some(ref account_id) = self.config.chatgpt_account_id {
            headers.insert(
                codex_headers::ACCOUNT_ID.to_owned(),
                account_id.as_str().to_owned(),
            );
        }
        if let Some(residency) = self.config.effective_residency() {
            headers.insert(codex_headers::RESIDENCY.to_owned(), residency.to_owned());
        }
        if let Some(raw_attestation) = attestation {
            if raw_attestation
                .bytes()
                .any(|byte| byte < 0x20 || byte == 0x7F)
            {
                return Err(OpenAiError::InvalidConfig(
                    "x-oai-attestation value must not contain ASCII control characters".to_owned(),
                ));
            }
            if !raw_attestation.trim().is_empty() {
                let validated = validate_attestation_value(raw_attestation)?;
                headers.insert(codex_headers::ATTESTATION.to_owned(), validated);
            }
        }
        if self.config.responses_lite {
            headers.insert(codex_headers::RESPONSES_LITE.to_owned(), "true".to_owned());
        }
        let session_header = plan.cache_routing_key.as_ref().map_or_else(
            || plan.session_id.to_string(),
            |key| key.as_str().to_owned(),
        );
        if !session_header.is_empty() {
            headers.insert(codex_headers::SESSION_ID.to_owned(), session_header.clone());
            headers.insert(codex_headers::CLIENT_REQUEST_ID.to_owned(), session_header);
        }
        Ok(headers)
    }

    fn wrap_broker_request(
        &self,
        url: String,
        headers: BTreeMap<String, String>,
        body: Vec<u8>,
        redirect_policy: RedirectPolicy,
        epochs: EpochSnapshot,
    ) -> HttpBrokerRequest {
        HttpBrokerRequest {
            method: "POST".to_owned(),
            url,
            headers,
            body,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some("authorization".to_owned()),
            credential_prefix: Some("Bearer ".to_owned()),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy,
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        }
    }

    /// Compute provider-specific [`ProjectionConstraints`] protecting compatible
    /// [`ReplayMode::NativeCompaction`] attachments and atomic tool-call/result pairs.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let compat_key = self
            .config
            .compatibility_key_for(effective_codex_model(&self.config, plan));

        let mut outline = ProjectionOutline::new(&plan.messages);
        outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
            att.compatibility_key == compat_key && att.replay_mode == ReplayMode::NativeCompaction
        }));
        outline.mark_exchange_ends();
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "forbid_plaintext_downgrade_of_signed_payloads",
                "codex_stateless_store_false",
            ],
            estimate_plan_tokens(plan, self.config.instructions_override.as_deref(), true),
        )
    }

    /// Execute a streaming Codex Responses turn returning the strongly typed [`OpenAiError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming Codex Responses turn with additive [`ModelRequestOptions`] (honoring
    /// `ServiceTier` and `CacheRetention`; stripping unsupported sampling parameters), with
    /// bounded pre-delta retry via [`oms_provider_support::retry::execute_pre_delta_with_retry`].
    ///
    /// When the server refuses encrypted reasoning, the request is sent once more without it. All
    /// requests of the turn share one retry budget.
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
        let omit_reasoning = self.no_encrypted_reasoning.load(Ordering::Relaxed);
        let request = AsyncMutex::new(TurnRequest {
            encoded: self.encode_turn(&turn, omit_reasoning)?,
            omit_reasoning,
            include_was_rejected: false,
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

        if request.into_inner().include_was_rejected {
            self.no_encrypted_reasoning.store(true, Ordering::Relaxed);
        }
        Ok(result)
    }

    fn encode_turn(
        &self,
        turn: &Turn<'_>,
        omit_reasoning: bool,
    ) -> Result<EncodedCodexRequest, OpenAiError> {
        let mut encode_opts = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(turn.connection_epoch)
            .with_request_options(turn.request_options)
            .with_replay_store(self.replay_store.as_ref())
            .with_omit_encrypted_reasoning(omit_reasoning);
        if let Some(resolver) = &self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(resolver) = &self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }
        if let Some(detail) = self.image_detail {
            encode_opts = encode_opts.with_image_detail(detail);
        }
        encode_codex_responses_request_internal(
            &self.config,
            turn.plan,
            &encode_opts,
            omit_reasoning,
        )
    }

    /// Execute a Codex remote compaction (`/responses/compact`) request through the brokered
    /// HTTP boundary with bounded pre-delta transient retry, persisting the resulting
    /// [`ReplayMode::NativeCompaction`] attachment into [`ReplayPayloadStore`].
    pub async fn compact_remote(
        &self,
        plan: &ProviderRequestPlan,
        compaction_options: &CodexCompactionOptions,
    ) -> Result<CodexCompactionResult, OpenAiError> {
        let connection_epoch = self.connection_epoch();
        // A retry with newer epochs would authorize a request that was encoded under the old ones.
        let epochs = self.epoch_provider.current_epochs();
        let mut encode_opts = EncodeOptions::new(self.clock.now_unix_ms())
            .with_connection_epoch(connection_epoch)
            .with_replay_store(self.replay_store.as_ref())
            .with_omit_encrypted_reasoning(self.no_encrypted_reasoning.load(Ordering::Relaxed));
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }
        if let Some(detail) = self.image_detail {
            encode_opts = encode_opts.with_image_detail(detail);
        }

        let encoded =
            encode_codex_compaction_request(&self.config, plan, &encode_opts, compaction_options)?;
        let policy = self.config.retry_policy;

        execute_pre_delta_with_retry(
            &policy,
            &self.cancel_signal,
            self.clock.as_ref(),
            |delay| self.retry_sleeper.sleep(delay),
            |_attempt_num| self.send_compaction_attempt(&encoded, plan, epochs),
        )
        .await
        .map_err(map_retry_error)
    }

    /// Run one attempt of the retry policy.
    ///
    /// When the server refuses encrypted reasoning, the request without it is sent inside the same
    /// attempt. A second run of the retry policy would start with a new budget.
    async fn send_turn_attempt(
        &self,
        turn: &Turn<'_>,
        request: &AsyncMutex<TurnRequest>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError> {
        // Attempts run one after another, so nothing else waits for this lock.
        let mut request = request.lock().await;
        let emitted_any_delta = AtomicBool::new(false);

        loop {
            let outcome = self
                .send_encoded_attempt(
                    &request.encoded,
                    turn,
                    ack_tracker.clone(),
                    &emitted_any_delta,
                )
                .await;
            let (PreDeltaAttemptOutcome::FatalError(error)
            | PreDeltaAttemptOutcome::RetryableError { error, .. }) = &outcome
            else {
                return outcome;
            };

            // RFC-0001 R9/R13: Never replay once any observable assistant delta has been emitted.
            let can_omit_reasoning = !emitted_any_delta.load(Ordering::Acquire)
                && !request.omit_reasoning
                && request.encoded.uses_encrypted_reasoning()
                && error.is_rejected_reasoning();
            if !can_omit_reasoning {
                return outcome;
            }

            if self.cancel_signal.is_cancelled() {
                return PreDeltaAttemptOutcome::FatalError(map_retry_error(
                    PreDeltaRetryError::Cancelled,
                ));
            }

            request.omit_reasoning = true;
            request.include_was_rejected = !request.encoded.has_encrypted_reasoning_input;
            request.encoded = match self.encode_turn(turn, true) {
                Ok(next) => next,
                Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
            };
        }
    }

    async fn send_encoded_attempt(
        &self,
        encoded: &EncodedCodexRequest,
        turn: &Turn<'_>,
        ack_tracker: TurnAckTracker,
        emitted_any_delta: &AtomicBool,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError> {
        let attestation = match self.resolve_attestation().await {
            Ok(value) => value,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let http_req = match self.build_http_request_with_epochs(
            encoded,
            turn.plan,
            attestation.as_deref(),
            turn.epochs,
        ) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let stream_resp = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_pre_response_error(sdk_err),
        };

        let status = stream_resp.status;
        self.record_response_quota_headers(&stream_resp.headers, status);
        if !(200..300).contains(&status) {
            let headers = stream_resp.headers.clone();
            let body = ResponseBody::new(stream_resp);
            let (provider_code, body_excerpt) =
                ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            return classify_http_error_outcome(
                status,
                &headers,
                provider_code,
                body_excerpt,
                self.clock.now_unix_ms(),
            );
        }

        let body = ResponseBody::new(stream_resp);
        let parse_ctx = ParseContext {
            connection_epoch: turn.connection_epoch,
            turn_id: turn.plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            delivered_injection_ids: encoded.delivered_injection_ids.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
            // Codex runs stateless (`store: false`), so continuations are never minted.
            continuation_ttl_ms: None,
        };
        let mut gate = EventGate::pre_delta_with_ack(turn.event_tx, ack_tracker);
        // Codex Responses is always stateless (`store: false`), so `allow_continuation` is `false`
        // to ensure neither `ContinuationUpdated` nor `Completed` ever emits a continuation even
        // when a server or proxy omits `"store": false` in the echoed response object.
        let parsed = parse_response(
            body,
            &parse_ctx,
            false,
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

    async fn send_compaction_attempt(
        &self,
        encoded: &EncodedCodexCompactionRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
    ) -> PreDeltaAttemptOutcome<CodexCompactionResult, OpenAiError> {
        let attestation = match self.resolve_attestation().await {
            Ok(value) => value,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let http_req = match self.build_compaction_http_request_with_epochs(
            encoded,
            plan,
            attestation.as_deref(),
            epochs,
        ) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };
        let stream_resp = match self.http_broker.execute_http_stream(http_req).await {
            Ok(resp) => resp,
            Err(sdk_err) => return classify_pre_response_error(sdk_err),
        };

        let status = stream_resp.status;
        self.record_response_quota_headers(&stream_resp.headers, status);
        if !(200..300).contains(&status) {
            let headers = stream_resp.headers.clone();
            let body = ResponseBody::new(stream_resp);
            let (provider_code, body_excerpt) =
                ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            return classify_http_error_outcome(
                status,
                &headers,
                provider_code,
                body_excerpt,
                self.clock.now_unix_ms(),
            );
        }

        let body = ResponseBody::new(stream_resp);
        let bytes = match body.read_to_end().await {
            Ok(bytes) => bytes,
            // HTTP 200 has already been received; do not re-send a compaction request.
            Err(sdk_err) => {
                return PreDeltaAttemptOutcome::FatalError(OpenAiError::Broker(sdk_err));
            }
        };
        match parse_codex_compaction_response(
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
    encoded: EncodedCodexRequest,
    omit_reasoning: bool,
    /// The server refused to return encrypted reasoning, not only a stored item.
    include_was_rejected: bool,
}

#[async_trait]
impl Provider for CodexResponsesProvider {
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
