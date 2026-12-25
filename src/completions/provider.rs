//! [`OpenAiChatCompletionsProvider`] over the brokered [`HttpCredentialBroker`] boundary.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions,
    ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope, ProviderRequestPlan,
    ProviderTurnResult,
};
use oms_provider_support::{
    ImageDetail, ImagePayloadResolver, ProjectionOutline, ResponseBody, RetryPolicy,
    StreamHealConfig, ThinkingCallback, ThinkingLoopConfig, estimate_plan_tokens,
    retry::PreDeltaAttemptOutcome,
};
use oms_sdk::{CancelSignal, ContributionResolver, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use super::{
    config::OpenAiChatCompletionsConfig,
    request::{EncodedChatCompletionsRequest, encode_chat_completions_request_with_options},
    response::{CHAT_ERROR_FORMAT, parse_chat_response},
};
use crate::{
    config::{
        Clock, EpochProvider, EpochSnapshot, LogicalCallIdAllocator, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock,
    },
    encode::EncodeOptions,
    error::OpenAiError,
    parse::ParseContext,
    quota::{OpenAiQuotaFetcher, ProviderQuotaSnapshot},
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
    retry::{
        EventGate, PendingTurnCommit, RetrySleeper, TokioRetrySleeper, TurnAckTracker,
        classify_http_error_outcome, classify_pre_response_error, classify_turn_completion,
        run_pre_delta_turn,
    },
    stream_guard::StreamGuardConfig,
};

/// `OpenAI` Chat Completions (`/v1/chat/completions`, `api: openai-completions`) provider
/// implementing [`oms_sdk::Provider`] (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or bearer tokens.
/// - Delegates `Authorization: Bearer <secret>` injection exclusively to the host broker
///   with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
pub struct OpenAiChatCompletionsProvider {
    config: OpenAiChatCompletionsConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    image_detail: Option<ImageDetail>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    stream_guard: StreamGuardConfig,
    last_quota: Mutex<Option<ProviderQuotaSnapshot>>,
    thinking_callback: Option<ThinkingCallback>,
    cancel_signal: CancelSignal,
    retry_sleeper: Arc<dyn RetrySleeper>,
    connection_epoch: AtomicU64,
    logical_call_ids: LogicalCallIdAllocator,
}

impl OpenAiChatCompletionsProvider {
    /// Construct a validated [`OpenAiChatCompletionsProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: OpenAiChatCompletionsConfig,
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
            thinking_callback: None,
            cancel_signal: CancelSignal::never(),
            retry_sleeper: Arc::new(TokioRetrySleeper),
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

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an optional [`ImagePayloadResolver`] to resolve canonical
    /// [`oms_contracts::ContentBlock::ImageRef`] blocks into inline `image_url` data URIs.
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

    /// Supply the store for replay payloads. The default store is in memory.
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

    /// Attach an optional live [`ThinkingCallback`] invoked on every extracted thinking delta
    /// (both `reasoning_content`/`reasoning` and split `<think>...</think>` blocks).
    pub fn with_thinking_callback(mut self, callback: ThinkingCallback) -> Self {
        self.thinking_callback = Some(callback);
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
    pub fn config(&self) -> &OpenAiChatCompletionsConfig {
        &self.config
    }

    /// Return the provider's active [`ConnectionEpoch`].
    pub fn connection_epoch(&self) -> ConnectionEpoch {
        ConnectionEpoch::new(self.connection_epoch.load(Ordering::Acquire))
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded `/v1/chat/completions` request.
    ///
    /// Strictly passes [`OpenAiChatCompletionsConfig::secret_handle`] to the host broker and
    /// NEVER embeds raw credentials in `headers` or `body`.
    pub fn build_http_request(
        &self,
        encoded: &EncodedChatCompletionsRequest,
        plan: &ProviderRequestPlan,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.build_http_request_with_epochs(encoded, plan, self.epoch_provider.current_epochs())
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedChatCompletionsRequest,
        plan: &ProviderRequestPlan,
        epochs: EpochSnapshot,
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

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(tool_call, tool_result)` exchange groups, protected spans, and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let mut outline = ProjectionOutline::new(&plan.messages);
        outline.mark_exchange_ends();
        outline.into_constraints(
            &[
                "preserve_atomic_tool_call_result_pairs",
                "require_unique_non_empty_native_call_ids",
                "strip_thinking_history_when_configured",
            ],
            estimate_plan_tokens(
                plan,
                self.config.instructions_override.as_deref(),
                !self.config.compat.strip_thinking_history,
            ),
        )
    }

    /// Execute a streaming `/v1/chat/completions` turn returning the strongly typed [`OpenAiError`].
    ///
    /// Events are sent as the response arrives. Pre-delta transient HTTP and benign
    /// empty-completion failures are retried according to [`OpenAiChatCompletionsConfig::retry_policy`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming `/v1/chat/completions` turn with additive [`ModelRequestOptions`]
    /// (service tier, cache retention, sampling controls), returning the strongly typed
    /// [`OpenAiError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        request_options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        request_options.validate()?;
        let now_unix_ms = self.clock.now_unix_ms();
        let conn_epoch = self.connection_epoch();

        let mut encode_opts = EncodeOptions::new(now_unix_ms)
            .with_connection_epoch(conn_epoch)
            .with_request_options(&request_options);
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
            encode_chat_completions_request_with_options(&self.config, &plan, &encode_opts)?;
        let epochs = self.epoch_provider.current_epochs();
        let policy = self.config.retry_policy;

        run_pre_delta_turn(
            &policy,
            &self.cancel_signal,
            self.clock.as_ref(),
            self.retry_sleeper.as_ref(),
            &event_tx,
            |_attempt_num, ack_tracker| {
                self.send_encoded_attempt(
                    &encoded,
                    &plan,
                    conn_epoch,
                    epochs,
                    &event_tx,
                    ack_tracker,
                )
            },
        )
        .await
    }

    async fn send_encoded_attempt(
        &self,
        encoded: &EncodedChatCompletionsRequest,
        plan: &ProviderRequestPlan,
        conn_epoch: ConnectionEpoch,
        epochs: EpochSnapshot,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, OpenAiError> {
        let http_req = match self.build_http_request_with_epochs(encoded, plan, epochs) {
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
                CHAT_ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            let error = OpenAiError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            };
            return classify_http_error_outcome(status, &headers, error, self.clock.now_unix_ms());
        }

        let body = ResponseBody::new(stream_resp);
        let parse_ctx = ParseContext {
            connection_epoch: conn_epoch,
            turn_id: plan.turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            // Chat Completions has no continuation.
            delivered_injection_ids: BTreeSet::new(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: None,
        };

        let mut gate = EventGate::pre_delta_with_ack(event_tx, ack_tracker);
        match parse_chat_response(
            body,
            &parse_ctx,
            &self.logical_call_ids,
            &mut gate,
            self.thinking_callback.as_ref(),
            self.replay_store.as_ref(),
            self.stream_guard,
        )
        .await
        {
            Ok(result) => classify_turn_completion(result, gate),
            // Once HTTP 200 has arrived, transport errors must not trigger another attempt.
            Err(error) => PreDeltaAttemptOutcome::FatalError(error),
        }
    }
}

#[async_trait]
impl Provider for OpenAiChatCompletionsProvider {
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
