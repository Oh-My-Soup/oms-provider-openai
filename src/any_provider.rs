//! One provider type for all `OpenAI` APIs (`/v1/responses`, `/v1/chat/completions`, and
//! `OpenAI` Codex `/codex/responses`).

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{
    ModelRequestOptions, ProjectionConstraints, ProviderEvent, ProviderRequestPlan,
    ProviderTurnResult,
};
use oms_provider_support::{
    ImagePayloadResolver, RetryPolicy, StreamHealConfig, ThinkingLoopConfig,
};
use oms_sdk::{Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    codex::CodexResponsesProvider, completions::OpenAiChatCompletionsProvider,
    endpoint::OpenAiApiKind, error::OpenAiError, provider::OpenAiResponsesProvider,
    quota::ProviderQuotaSnapshot, replay::ReplayPayloadStore, stream_guard::StreamGuardConfig,
};

/// Unified polymorphic `OpenAI` provider enum driving `/v1/responses`
/// ([`OpenAiResponsesProvider`]), `/v1/chat/completions` ([`OpenAiChatCompletionsProvider`]), or
/// `OpenAI` Codex `/codex/responses` ([`CodexResponsesProvider`]) seamlessly through
/// `Arc<dyn oms_sdk::Provider>`.
pub enum AnyOpenAiProvider {
    Responses(OpenAiResponsesProvider),
    ChatCompletions(OpenAiChatCompletionsProvider),
    CodexResponses(CodexResponsesProvider),
}

impl AnyOpenAiProvider {
    pub const fn api_kind(&self) -> OpenAiApiKind {
        match self {
            Self::Responses(_) => OpenAiApiKind::Responses,
            Self::ChatCompletions(_) => OpenAiApiKind::ChatCompletions,
            Self::CodexResponses(_) => OpenAiApiKind::CodexResponses,
        }
    }

    pub fn endpoint_url(&self) -> &str {
        match self {
            Self::Responses(provider) => &provider.config().endpoint_url,
            Self::ChatCompletions(provider) => &provider.config().endpoint_url,
            Self::CodexResponses(provider) => &provider.config().endpoint_url,
        }
    }

    pub fn model(&self) -> &str {
        match self {
            Self::Responses(provider) => &provider.config().model,
            Self::ChatCompletions(provider) => &provider.config().model,
            Self::CodexResponses(provider) => &provider.config().model,
        }
    }

    /// Supply the store for replay payloads. The default store is in memory.
    pub fn with_replay_store(self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        match self {
            Self::Responses(provider) => Self::Responses(provider.with_replay_store(store)),
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_replay_store(store))
            }
            Self::CodexResponses(provider) => {
                Self::CodexResponses(provider.with_replay_store(store))
            }
        }
    }

    /// Supply an [`ImagePayloadResolver`] for multimodal `ImageRef` encoding.
    pub fn with_image_resolver(self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        match self {
            Self::Responses(provider) => Self::Responses(provider.with_image_resolver(resolver)),
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_image_resolver(resolver))
            }
            Self::CodexResponses(provider) => {
                Self::CodexResponses(provider.with_image_resolver(resolver))
            }
        }
    }

    /// Override the bounded pre-delta [`RetryPolicy`].
    pub fn with_retry_policy(self, retry_policy: RetryPolicy) -> Self {
        match self {
            Self::Responses(provider) => Self::Responses(provider.with_retry_policy(retry_policy)),
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_retry_policy(retry_policy))
            }
            Self::CodexResponses(provider) => {
                Self::CodexResponses(provider.with_retry_policy(retry_policy))
            }
        }
    }

    /// Configure the streaming markup healer and thinking-loop detector guard across all backends.
    pub fn with_stream_guard(self, guard: StreamGuardConfig) -> Self {
        match self {
            Self::Responses(provider) => Self::Responses(provider.with_stream_guard(guard)),
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_stream_guard(guard))
            }
            Self::CodexResponses(provider) => {
                Self::CodexResponses(provider.with_stream_guard(guard))
            }
        }
    }

    /// Override [`StreamHealConfig`] on the active stream guard.
    pub fn with_stream_heal_config(self, config: Option<StreamHealConfig>) -> Self {
        match self {
            Self::Responses(provider) => Self::Responses(provider.with_stream_heal_config(config)),
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_stream_heal_config(config))
            }
            Self::CodexResponses(provider) => {
                Self::CodexResponses(provider.with_stream_heal_config(config))
            }
        }
    }

    /// Override [`ThinkingLoopConfig`] on the active stream guard.
    pub fn with_thinking_loop_config(self, config: Option<ThinkingLoopConfig>) -> Self {
        match self {
            Self::Responses(provider) => {
                Self::Responses(provider.with_thinking_loop_config(config))
            }
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_thinking_loop_config(config))
            }
            Self::CodexResponses(provider) => {
                Self::CodexResponses(provider.with_thinking_loop_config(config))
            }
        }
    }

    /// Return the latest [`ProviderQuotaSnapshot`] captured from HTTP response headers, if any.
    pub fn last_quota_snapshot(&self) -> Option<ProviderQuotaSnapshot> {
        match self {
            Self::Responses(provider) => provider.last_quota_snapshot(),
            Self::ChatCompletions(provider) => provider.last_quota_snapshot(),
            Self::CodexResponses(provider) => provider.last_quota_snapshot(),
        }
    }

    /// Wrap this unified provider in an `Arc<dyn Provider>` trait object.
    pub fn into_arc_provider(self) -> Arc<dyn Provider> {
        Arc::new(self)
    }

    /// Execute a streaming turn returning the strongly typed [`OpenAiError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        match self {
            Self::Responses(provider) => provider.stream_turn_typed(plan, event_tx).await,
            Self::ChatCompletions(provider) => provider.stream_turn_typed(plan, event_tx).await,
            Self::CodexResponses(provider) => provider.stream_turn_typed(plan, event_tx).await,
        }
    }

    /// Execute a streaming turn with additive [`ModelRequestOptions`], returning the strongly
    /// typed [`OpenAiError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, OpenAiError> {
        match self {
            Self::Responses(provider) => {
                provider
                    .stream_turn_with_options_typed(plan, options, event_tx)
                    .await
            }
            Self::ChatCompletions(provider) => {
                provider
                    .stream_turn_with_options_typed(plan, options, event_tx)
                    .await
            }
            Self::CodexResponses(provider) => {
                provider
                    .stream_turn_with_options_typed(plan, options, event_tx)
                    .await
            }
        }
    }
}

impl From<OpenAiResponsesProvider> for AnyOpenAiProvider {
    fn from(provider: OpenAiResponsesProvider) -> Self {
        Self::Responses(provider)
    }
}

impl From<OpenAiChatCompletionsProvider> for AnyOpenAiProvider {
    fn from(provider: OpenAiChatCompletionsProvider) -> Self {
        Self::ChatCompletions(provider)
    }
}

impl From<CodexResponsesProvider> for AnyOpenAiProvider {
    fn from(provider: CodexResponsesProvider) -> Self {
        Self::CodexResponses(provider)
    }
}

#[async_trait]
impl Provider for AnyOpenAiProvider {
    fn provider_id(&self) -> &str {
        match self {
            Self::Responses(provider) => provider.provider_id(),
            Self::ChatCompletions(provider) => provider.provider_id(),
            Self::CodexResponses(provider) => provider.provider_id(),
        }
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        match self {
            Self::Responses(provider) => provider.projection_constraints(plan).await,
            Self::ChatCompletions(provider) => provider.projection_constraints(plan).await,
            Self::CodexResponses(provider) => provider.projection_constraints(plan).await,
        }
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        match self {
            Self::Responses(provider) => provider.stream_turn(plan, event_tx).await,
            Self::ChatCompletions(provider) => provider.stream_turn(plan, event_tx).await,
            Self::CodexResponses(provider) => provider.stream_turn(plan, event_tx).await,
        }
    }

    async fn stream_turn_with_options(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        match self {
            Self::Responses(provider) => {
                provider
                    .stream_turn_with_options(plan, options, event_tx)
                    .await
            }
            Self::ChatCompletions(provider) => {
                provider
                    .stream_turn_with_options(plan, options, event_tx)
                    .await
            }
            Self::CodexResponses(provider) => {
                provider
                    .stream_turn_with_options(plan, options, event_tx)
                    .await
            }
        }
    }
}
