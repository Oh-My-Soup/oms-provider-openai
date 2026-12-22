//! [`OpenAiChatCompletionsProvider`] over the brokered [`HttpCredentialBroker`] boundary.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use async_trait::async_trait;
use oms_contracts::{
    ConnectionEpoch, CredentialScope, HttpBrokerRequest, LogicalCallId, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_provider_support::{
    ProjectionOutline, ResponseBody, ThinkingCallback, estimate_plan_tokens,
};
use oms_sdk::{ContributionResolver, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use super::{
    config::OpenAiChatCompletionsConfig,
    request::{EncodedChatCompletionsRequest, encode_chat_completions_request_with_options},
    response::{CHAT_ERROR_FORMAT, parse_chat_response},
};
use crate::{
    config::{
        Clock, EpochProvider, LogicalCallIdAllocator, PROVIDER_MODULE_ID, StaticEpochProvider,
        SystemClock,
    },
    encode::EncodeOptions,
    error::OpenAiError,
    parse::ParseContext,
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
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
    replay_store: Arc<dyn ReplayPayloadStore>,
    thinking_callback: Option<ThinkingCallback>,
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
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            thinking_callback: None,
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

    /// Supply the store for replay payloads. The default store is in memory.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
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
    /// Events are sent as the response arrives.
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

        let encoded =
            encode_chat_completions_request_with_options(&self.config, &plan, &encode_opts)?;
        let http_req = self.build_http_request(&encoded, &plan)?;

        let body = ResponseBody::new(self.http_broker.execute_http_stream(http_req).await?);

        let status = body.status();
        if !(200..300).contains(&status) {
            let (provider_code, body_excerpt) =
                CHAT_ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            return Err(OpenAiError::HttpStatus {
                status,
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
            // Chat Completions has no continuation.
            delivered_injection_ids: BTreeSet::new(),
            now_unix_ms: self.clock.now_unix_ms(),
            continuation_ttl_ms: None,
        };

        parse_chat_response(
            body,
            &parse_ctx,
            &self.logical_call_ids,
            &event_tx,
            self.thinking_callback.as_ref(),
            self.replay_store.as_ref(),
        )
        .await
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
}
