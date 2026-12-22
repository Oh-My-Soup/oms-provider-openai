//! Configuration, epoch fencing, clock abstraction, and checked `LogicalCallId`
//! allocation for `oms-provider-openai` (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19).

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};

use crate::error::OpenAiError;

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-openai";

/// Package version of `oms-provider-openai`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const OPENAI_RESPONSES_API_FAMILY: &str = "openai_responses";

/// Default `OpenAI` Responses API endpoint URL.
pub const DEFAULT_OPENAI_RESPONSES_ENDPOINT: &str = "https://api.openai.com/v1/responses";

/// Default `OpenAI` Codex Responses endpoint URL.
pub const DEFAULT_CODEX_RESPONSES_ENDPOINT: &str =
    "https://chatgpt.com/backend-api/codex/responses";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "openai-responses-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "responses-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Default ephemeral continuation TTL in milliseconds (1 hour).
pub const DEFAULT_CONTINUATION_TTL_MS: u64 = 3_600_000;

/// Configuration for [`crate::OpenAiResponsesProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] rather than raw API keys or bearer
/// tokens (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiResponsesConfig {
    /// Target `OpenAI` / Codex Responses endpoint URL.
    pub endpoint_url: String,
    /// Default model identifier (used when `ProviderRequestPlan::model` is empty).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes!).
    pub secret_handle: SecretHandleId,
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional explicit `max_output_tokens` ceiling.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional system/developer instructions override sent via Responses `instructions`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions_override: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Optional TTL in milliseconds for ephemeral [`oms_contracts::Continuation`] handles.
    #[serde(default = "default_continuation_ttl_ms")]
    pub continuation_ttl_ms: Option<u64>,
    /// Whether to request SSE streaming (`"stream": true`).
    #[serde(default = "default_true")]
    pub stream: bool,
    /// Optional `OpenAI` Responses `store` flag (`Some(true)` / `Some(false)` / `None` to omit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_responses: Option<bool>,
    /// Optional reasoning effort forwarded to `OpenAI` Responses (`"minimal"`, `"low"`,
    /// `"medium"`, `"high"`, `"xhigh"`). Values `"off"` / `"none"` / `"disabled"` omit
    /// the `"reasoning"` field on the wire.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default for the Option field continuation_ttl_ms"
)]
const fn default_continuation_ttl_ms() -> Option<u64> {
    Some(DEFAULT_CONTINUATION_TTL_MS)
}

const fn default_true() -> bool {
    true
}

impl OpenAiResponsesConfig {
    /// Create a new configuration with secure defaults (`RedirectPolicy::DenyAll`,
    /// SSE streaming enabled, opaque [`SecretHandleId`]).
    pub fn new(
        endpoint_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
            model: model.into(),
            account_affinity,
            secret_handle,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            max_output_tokens: None,
            instructions_override: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            continuation_ttl_ms: Some(DEFAULT_CONTINUATION_TTL_MS),
            stream: true,
            store_responses: None,
            reasoning_effort: None,
        }
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_instructions_override(mut self, instructions: impl Into<String>) -> Self {
        self.instructions_override = Some(instructions.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_continuation_ttl_ms(mut self, ttl_ms: Option<u64>) -> Self {
        self.continuation_ttl_ms = ttl_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    pub fn with_store_responses(mut self, store: Option<bool>) -> Self {
        self.store_responses = store;
        self
    }

    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), OpenAiError> {
        let url = self.endpoint_url.trim();
        if url.is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "endpoint_url must not be empty".to_owned(),
            ));
        }
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(OpenAiError::InvalidConfig(format!(
                "endpoint_url `{url}` must start with https:// or http://"
            )));
        }
        if self.model.trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.compat_class.trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(OpenAiError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(OpenAiError::InvalidConfig(
                    "OpenAI Responses provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s
    /// and ephemeral `Continuation` validity (RFC-0001 §4.4 Slot 1).
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: OPENAI_RESPONSES_API_FAMILY.to_owned(),
            endpoint: self.endpoint_url.clone(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs (`lease_epoch`, `policy_epoch`, `capability_epoch`)
/// forwarded to [`oms_sdk::HttpCredentialBroker`] for dispatch-time revalidation.
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider suitable for live `oms-runtime` integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "fields are named after the fencing epochs in EpochSnapshot"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps and continuation expiration.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests (e.g., Scenario 12 continuation expiry).
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        let mut current = self.now_ms.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(delta_ms);
            match self.now_ms.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 §2.2, B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    /// Create an allocator starting from `first_id` (must be non-zero).
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    /// Allocate the next unique [`LogicalCallId`] using checked non-wrapping arithmetic.
    ///
    /// Never wraps or reuses an identifier.
    pub fn allocate(&self) -> Result<LogicalCallId, OpenAiError> {
        // Reserve `0` as sentinel for exhausted counter after yielding `u64::MAX`.
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(OpenAiError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
