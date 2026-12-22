//! One provider type for both `OpenAI` APIs.

use std::sync::Arc;

use async_trait::async_trait;
use oms_contracts::{
    ProjectionConstraints, ProviderEvent, ProviderRequestPlan, ProviderTurnResult,
};
use oms_sdk::{Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    completions::OpenAiChatCompletionsProvider, endpoint::OpenAiApiKind, error::OpenAiError,
    provider::OpenAiResponsesProvider, replay::ReplayPayloadStore,
};

/// Unified polymorphic `OpenAI` provider enum driving either `/v1/responses`
/// ([`OpenAiResponsesProvider`]) or `/v1/chat/completions`
/// ([`OpenAiChatCompletionsProvider`]) seamlessly through `Arc<dyn oms_sdk::Provider>`.
pub enum AnyOpenAiProvider {
    Responses(OpenAiResponsesProvider),
    ChatCompletions(OpenAiChatCompletionsProvider),
}

impl AnyOpenAiProvider {
    pub const fn api_kind(&self) -> OpenAiApiKind {
        match self {
            Self::Responses(_) => OpenAiApiKind::Responses,
            Self::ChatCompletions(_) => OpenAiApiKind::ChatCompletions,
        }
    }

    pub fn endpoint_url(&self) -> &str {
        match self {
            Self::Responses(provider) => &provider.config().endpoint_url,
            Self::ChatCompletions(provider) => &provider.config().endpoint_url,
        }
    }

    pub fn model(&self) -> &str {
        match self {
            Self::Responses(provider) => &provider.config().model,
            Self::ChatCompletions(provider) => &provider.config().model,
        }
    }

    /// Supply the store for replay payloads. The default store is in memory.
    pub fn with_replay_store(self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        match self {
            Self::Responses(provider) => Self::Responses(provider.with_replay_store(store)),
            Self::ChatCompletions(provider) => {
                Self::ChatCompletions(provider.with_replay_store(store))
            }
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

#[async_trait]
impl Provider for AnyOpenAiProvider {
    fn provider_id(&self) -> &str {
        match self {
            Self::Responses(provider) => provider.provider_id(),
            Self::ChatCompletions(provider) => provider.provider_id(),
        }
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        match self {
            Self::Responses(provider) => provider.projection_constraints(plan).await,
            Self::ChatCompletions(provider) => provider.projection_constraints(plan).await,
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
        }
    }
}
