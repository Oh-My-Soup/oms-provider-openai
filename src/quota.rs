//! Typed `OpenAI` and `OpenAI` Codex quota snapshots, rate-limit header parsing, and brokered
//! `ChatGPT` `OAuth` usage/reset credit fetching for `oms usage` / `/usage`
//! (RFC-0001 §4.3, R19, B5, `CS-34`, `CS-36`, `CS-37`, `CS-54`, `CS-56`).

mod codex;
mod headers;

use std::{collections::BTreeMap, fmt, sync::Arc};

use oms_contracts::{
    CredentialScope, HttpBrokerRequest, ProviderAccountAffinity, RedirectPolicy, SecretHandleId,
};
use oms_provider_support::ResponseBody;
use oms_sdk::HttpCredentialBroker;
use serde::{Deserialize, Serialize};

pub use self::{
    codex::{
        CodexResetConsumeResult, CodexResetCredit, CodexResetCreditList,
        parse_codex_reset_credits_json, parse_codex_usage_json, pick_soonest_expiring_credit,
    },
    headers::{parse_openai_duration_ms, parse_rate_limit_headers},
};
use crate::{
    codex::{ChatGptAccountId, codex_headers},
    config::{
        Clock, DEFAULT_TIMEOUT_MS, EpochProvider, PROVIDER_MODULE_ID, StaticEpochProvider,
        SystemClock,
    },
    endpoint::{
        DEFAULT_CODEX_BASE_URL, resolve_codex_reset_credits_consume_endpoint,
        resolve_codex_reset_credits_endpoint, resolve_codex_usage_endpoint,
    },
    error::OpenAiError,
    parse::ERROR_FORMAT,
};

/// Upper bound in bytes on quota/usage endpoint `JSON` responses (`CS-37`).
pub const MAX_QUOTA_RESPONSE_BYTES: usize = 1_048_576;

/// Upper bound on parsed quota windows per [`ProviderQuotaSnapshot`] (`CS-37`).
pub const MAX_QUOTA_WINDOWS: usize = 64;

/// Upper bound on parsed Codex saved rate-limit reset credits (`CS-37`).
pub const MAX_RESET_CREDITS: usize = 64;

/// Upper bound on reset-credit identifier and idempotency key tokens (`CS-37`).
const MAX_RESET_TOKEN_BYTES: usize = 256;

/// Quantitative unit reported by a [`QuotaWindow`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotaUnit {
    Percent,
    Tokens,
    Requests,
    Credits,
    Usd,
    Unknown,
}

impl QuotaUnit {
    /// Canonical lowercase wire name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Percent => "percent",
            Self::Tokens => "tokens",
            Self::Requests => "requests",
            Self::Credits => "credits",
            Self::Usd => "usd",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for QuotaUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Utilization status of a [`QuotaWindow`] or [`ProviderQuotaSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotaStatus {
    Ok,
    Warning,
    Exhausted,
    Unknown,
}

impl QuotaStatus {
    /// Canonical lowercase wire name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warning => "warning",
            Self::Exhausted => "exhausted",
            Self::Unknown => "unknown",
        }
    }
}

impl fmt::Display for QuotaStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Provenance of a [`ProviderQuotaSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuotaSource {
    /// Parsed from `OpenAI` `x-ratelimit-*` HTTP response headers.
    RateLimitHeaders,
    /// Parsed from `OpenAI` Codex `x-codex-{primary,secondary}-*` HTTP response headers.
    CodexRateLimitHeaders,
    /// Fetched from the `OpenAI` Codex `ChatGPT` `OAuth` `/wham/usage` endpoint.
    CodexUsageEndpoint,
}

/// One normalized quota / rate-limit window inside a [`ProviderQuotaSnapshot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuotaWindow {
    /// Stable identifier (for example `"requests"`, `"tokens"`, `"openai-codex:primary"`,
    /// `"openai-codex:spark:primary"`, `"openai-codex:spend-cap"`).
    pub id: String,
    /// Human-readable label for `oms usage` / `/usage` rendering.
    pub label: String,
    /// Quantitative unit (`percent`, `requests`, `tokens`, `credits`, etc.).
    pub unit: QuotaUnit,
    /// Used amount in `unit`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used: Option<f64>,
    /// Maximum allowance in `unit`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<f64>,
    /// Remaining allowance in `unit`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<f64>,
    /// Normalized fraction used in `0.0..=1.0`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_fraction: Option<f64>,
    /// Normalized fraction remaining in `0.0..=1.0`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_fraction: Option<f64>,
    /// Window duration in milliseconds, when known (for example `18_000_000` for 5 hours).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_duration_ms: Option<u64>,
    /// Absolute window reset timestamp in milliseconds since UNIX epoch, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at_unix_ms: Option<u64>,
    /// Evaluated utilization status (`ok`, `warning`, `exhausted`, `unknown`).
    pub status: QuotaStatus,
    /// Optional model or metered-feature scope (omitted for account-wide windows).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_scope: Option<String>,
    /// Optional tier tag (for example `"spark"` or `"credits"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<String>,
}

/// Paid-credits overage state reported on Codex `/wham/usage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuotaCreditBalance {
    pub has_credits: bool,
    pub unlimited: bool,
    pub overage_limit_reached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub balance: Option<f64>,
}

/// Banked Codex rate-limit reset credits summary attached to [`ProviderQuotaSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuotaResetCredits {
    /// Number of banked resets currently available for redemption.
    pub available_count: u32,
    /// Individual available credit records when `/wham/rate-limit-reset-credits` was queried.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub credits: Vec<CodexResetCredit>,
}

/// Typed provider quota and rate-limit snapshot consumed by `oms usage` / `/usage`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderQuotaSnapshot {
    /// Logical provider identifier (`"openai"` or `"openai-codex"`).
    pub provider: String,
    /// Source that produced this snapshot.
    pub source: QuotaSource,
    /// Timestamp in milliseconds since UNIX epoch when this snapshot was observed.
    pub fetched_at_unix_ms: u64,
    /// Account plan label reported by the backend (for example `"plus"`, `"pro"`, `"promax"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan_type: Option<String>,
    /// Authoritative backend request verdict when reported (`true` = serving allowed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed: Option<bool>,
    /// Whether the backend reported that the plan allowance limit was reached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit_reached: Option<bool>,
    /// `true` when paid credits cover overage past a spent plan window so the account remains
    /// usable.
    #[serde(default)]
    pub credit_overage: bool,
    /// Optional `Retry-After` backoff duration in milliseconds parsed from HTTP headers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// Normalized quota windows (`requests`, `tokens`, `5h`, `7d`, `spend-cap`, etc.).
    #[serde(default)]
    pub windows: Vec<QuotaWindow>,
    /// Optional paid-credits overage balance details.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub credits: Option<QuotaCreditBalance>,
    /// Optional banked rate-limit reset credits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_credits: Option<QuotaResetCredits>,
}

impl ProviderQuotaSnapshot {
    /// Look up a specific [`QuotaWindow`] by its stable `id`.
    pub fn window(&self, id: &str) -> Option<&QuotaWindow> {
        self.windows.iter().find(|window| window.id == id)
    }

    /// Derive the aggregate account-level [`QuotaStatus`] across account-wide windows and
    /// backend verdicts. Per-model scoped windows (for example Spark) do not mark the whole
    /// account exhausted on their own.
    pub fn overall_status(&self) -> QuotaStatus {
        if self.limit_reached == Some(true) && !self.credit_overage {
            return QuotaStatus::Exhausted;
        }
        let mut saw_warning = false;
        let mut saw_ok = false;
        for window in &self.windows {
            if window.model_scope.is_some() {
                continue;
            }
            match window.status {
                QuotaStatus::Exhausted => return QuotaStatus::Exhausted,
                QuotaStatus::Warning => saw_warning = true,
                QuotaStatus::Ok => saw_ok = true,
                QuotaStatus::Unknown => {}
            }
        }
        if saw_warning {
            QuotaStatus::Warning
        } else if saw_ok || self.allowed == Some(true) {
            QuotaStatus::Ok
        } else {
            QuotaStatus::Unknown
        }
    }

    /// Returns `true` when [`Self::overall_status`] is [`QuotaStatus::Exhausted`].
    pub fn is_exhausted(&self) -> bool {
        self.overall_status() == QuotaStatus::Exhausted
    }
}

/// Configuration for [`OpenAiQuotaFetcher`].
///
/// Strictly holds an opaque [`SecretHandleId`] rather than raw `OAuth` access tokens or API keys
/// (RFC-0001 §4.3, R19, B5, `CS-54`, `CS-56`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpenAiQuotaFetcherConfig {
    /// Base URL for Codex account-API requests (`wham/usage` and
    /// `wham/rate-limit-reset-credits`). Defaults to [`DEFAULT_CODEX_BASE_URL`].
    pub usage_base_url: String,
    /// Account affinity tag scoped into broker [`CredentialScope`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered `OAuth` credential handle (NEVER raw bearer token bytes!).
    pub secret_handle: SecretHandleId,
    /// Optional validated `ChatGPT` workspace/account identifier (`chatgpt-account-id`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chatgpt_account_id: Option<ChatGptAccountId>,
    /// HTTP timeout in milliseconds for quota requests.
    #[serde(default = "default_quota_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether [`OpenAiQuotaFetcher::fetch_codex_usage`] performs a follow-up
    /// `GET /wham/rate-limit-reset-credits` when `available_count > 0` (defaults to `true`).
    #[serde(default = "default_true")]
    pub fetch_reset_credit_details: bool,
}

const fn default_quota_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_true() -> bool {
    true
}

impl OpenAiQuotaFetcherConfig {
    /// Construct a configuration targeting the official `ChatGPT` Codex account backend
    /// ([`DEFAULT_CODEX_BASE_URL`]).
    pub fn new(account_affinity: ProviderAccountAffinity, secret_handle: SecretHandleId) -> Self {
        Self::with_base_url(DEFAULT_CODEX_BASE_URL, account_affinity, secret_handle)
    }

    /// Construct a configuration targeting a custom base URL (for example a local loopback mock
    /// server in tests).
    pub fn with_base_url(
        usage_base_url: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            usage_base_url: usage_base_url.into(),
            account_affinity,
            secret_handle,
            chatgpt_account_id: None,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            fetch_reset_credit_details: true,
        }
    }

    /// Bind an explicit validated `chatgpt-account-id` header value.
    pub fn with_chatgpt_account_id(mut self, account_id: ChatGptAccountId) -> Self {
        self.chatgpt_account_id = Some(account_id);
        self
    }

    /// Override the HTTP timeout in milliseconds.
    pub const fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    /// Enable or disable follow-up fetching of `/wham/rate-limit-reset-credits` details.
    pub const fn with_fetch_reset_credit_details(mut self, enabled: bool) -> Self {
        self.fetch_reset_credit_details = enabled;
        self
    }

    /// Build a validated [`OpenAiQuotaFetcherConfig`] from an `oms-auth`
    /// [`oms_auth::BrokeredCredentialHandle`] and optional non-secret
    /// [`oms_auth::StoredCredentialMeta`] (`feature = "oms-auth"`).
    #[cfg(feature = "oms-auth")]
    pub fn from_brokered_handle(
        handle: &oms_auth::BrokeredCredentialHandle,
        meta: Option<&oms_auth::StoredCredentialMeta>,
    ) -> Result<Self, OpenAiError> {
        if handle.provider != oms_auth::ProviderId::openai_codex() {
            return Err(OpenAiError::InvalidConfig(format!(
                "expected brokered handle for `openai-codex`, got `{}`",
                handle.provider
            )));
        }
        if handle.provider_instance != PROVIDER_MODULE_ID {
            return Err(OpenAiError::InvalidConfig(format!(
                "expected brokered handle scoped to `{PROVIDER_MODULE_ID}`, got `{}`",
                handle.provider_instance
            )));
        }
        if !handle
            .credential_header
            .eq_ignore_ascii_case("authorization")
            || handle.credential_prefix.as_deref() != Some("Bearer ")
        {
            return Err(OpenAiError::InvalidConfig(
                "expected brokered handle configured for `authorization` with `Bearer ` prefix"
                    .to_owned(),
            ));
        }
        if let Some(stored) = meta {
            if stored.id != handle.credential_id
                || stored.provider != handle.provider
                || stored.account_affinity != handle.account_affinity
                || stored.identity_key != handle.identity_key
            {
                return Err(OpenAiError::InvalidConfig(
                    "stored credential metadata does not match brokered credential handle"
                        .to_owned(),
                ));
            }
        }
        let mut config = Self::new(
            handle.account_affinity.clone(),
            handle.secret_handle.clone(),
        );
        if let Some(account_id_raw) = meta
            .and_then(|stored| stored.account_id.as_deref())
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            config.chatgpt_account_id = Some(ChatGptAccountId::new(account_id_raw)?);
        }
        config.validate()?;
        Ok(config)
    }

    /// Validate structural and security invariants fail-closed (`CS-34`).
    pub fn validate(&self) -> Result<(), OpenAiError> {
        if self
            .usage_base_url
            .bytes()
            .any(|byte| byte < 0x20 || byte == 0x7F)
        {
            return Err(OpenAiError::InvalidConfig(
                "usage_base_url must not contain ASCII control characters".to_owned(),
            ));
        }
        let url = self.usage_base_url.trim();
        if url.is_empty() {
            return Err(OpenAiError::InvalidConfig(
                "usage_base_url must not be empty".to_owned(),
            ));
        }
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(OpenAiError::InvalidConfig(
                "usage_base_url must start with https:// or http://".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(OpenAiError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Brokered `OpenAI` & `OpenAI` Codex quota fetcher and header parser for `oms usage` / `/usage`.
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`SecretHandleId`].
/// - Always enforces [`RedirectPolicy::DenyAll`] on every quota/reset request.
/// - Never holds, inspects, or logs raw API keys or `OAuth` bearer tokens.
pub struct OpenAiQuotaFetcher {
    config: OpenAiQuotaFetcherConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
}

impl OpenAiQuotaFetcher {
    /// Construct a validated [`OpenAiQuotaFetcher`] bound to the host [`HttpCredentialBroker`].
    pub fn new(
        config: OpenAiQuotaFetcherConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, OpenAiError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every brokered HTTP request.
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (for example [`crate::FixedClock`] in tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Borrow the fetcher's immutable configuration.
    pub const fn config(&self) -> &OpenAiQuotaFetcherConfig {
        &self.config
    }

    /// Parse `OpenAI` `x-ratelimit-*` and/or Codex `x-codex-{primary,secondary}-*` HTTP response
    /// headers into a typed [`ProviderQuotaSnapshot`].
    pub fn parse_rate_limit_headers(
        headers: &BTreeMap<String, String>,
        now_unix_ms: u64,
        response_status: Option<u16>,
    ) -> Option<ProviderQuotaSnapshot> {
        parse_rate_limit_headers(headers, now_unix_ms, response_status)
    }

    /// Parse a Codex `/wham/usage` `JSON` response body into a typed [`ProviderQuotaSnapshot`].
    pub fn parse_codex_usage_json(
        json_bytes: &[u8],
        now_unix_ms: u64,
    ) -> Result<ProviderQuotaSnapshot, OpenAiError> {
        parse_codex_usage_json(json_bytes, now_unix_ms)
    }

    /// Parse a Codex `/wham/rate-limit-reset-credits` `JSON` response body.
    pub fn parse_codex_reset_credits_json(
        json_bytes: &[u8],
    ) -> Result<CodexResetCreditList, OpenAiError> {
        parse_codex_reset_credits_json(json_bytes)
    }

    /// Build the brokered `GET /wham/usage` request (`RedirectPolicy::DenyAll`).
    pub fn build_codex_usage_request(&self) -> Result<HttpBrokerRequest, OpenAiError> {
        self.config.validate()?;
        let url = resolve_codex_usage_endpoint(&self.config.usage_base_url);
        Ok(self.wrap_broker_request("GET", url, false, Vec::new()))
    }

    /// Build the brokered `GET /wham/rate-limit-reset-credits` request
    /// (`RedirectPolicy::DenyAll`).
    pub fn build_codex_reset_credits_request(&self) -> Result<HttpBrokerRequest, OpenAiError> {
        self.config.validate()?;
        let url = resolve_codex_reset_credits_endpoint(&self.config.usage_base_url);
        Ok(self.wrap_broker_request("GET", url, false, Vec::new()))
    }

    /// Build the brokered `POST /wham/rate-limit-reset-credits/consume` request
    /// (`RedirectPolicy::DenyAll`), validating `credit_id` and `redeem_request_id` fail-closed.
    pub fn build_codex_reset_consume_request(
        &self,
        credit_id: &str,
        redeem_request_id: &str,
    ) -> Result<HttpBrokerRequest, OpenAiError> {
        self.config.validate()?;
        let clean_credit_id = validate_reset_token("credit_id", credit_id)?;
        let clean_redeem_id = validate_reset_token("redeem_request_id", redeem_request_id)?;
        let url = resolve_codex_reset_credits_consume_endpoint(&self.config.usage_base_url);
        let mut payload = serde_json::Map::new();
        payload.insert(
            "credit_id".to_owned(),
            serde_json::Value::String(clean_credit_id),
        );
        payload.insert(
            "redeem_request_id".to_owned(),
            serde_json::Value::String(clean_redeem_id),
        );
        if let Some(ref account_id) = self.config.chatgpt_account_id {
            payload.insert(
                "account_id".to_owned(),
                serde_json::Value::String(account_id.as_str().to_owned()),
            );
        }
        let body = serde_json::to_vec(&serde_json::Value::Object(payload))
            .map_err(|error| OpenAiError::Json(error.to_string()))?;
        Ok(self.wrap_broker_request("POST", url, true, body))
    }

    /// Fetch the current Codex `ChatGPT` `OAuth` quota snapshot from `/wham/usage`, optionally
    /// enriching available reset credits from `/wham/rate-limit-reset-credits`.
    pub async fn fetch_codex_usage(&self) -> Result<ProviderQuotaSnapshot, OpenAiError> {
        let req = self.build_codex_usage_request()?;
        let (status, body) = self.execute_json_request(req).await?;
        if !(200..300).contains(&status) {
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&body);
            return Err(OpenAiError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            });
        }
        let now_unix_ms = self.clock.now_unix_ms();
        let mut snapshot = parse_codex_usage_json(&body, now_unix_ms)?;

        if self.config.fetch_reset_credit_details
            && snapshot
                .reset_credits
                .as_ref()
                .is_some_and(|rc| rc.available_count > 0)
        {
            if let Ok(detail_list) = self.fetch_codex_reset_credits().await {
                if let Some(ref mut reset_credits) = snapshot.reset_credits {
                    reset_credits.available_count = detail_list.available_count;
                    reset_credits.credits = detail_list
                        .credits
                        .into_iter()
                        .filter(|credit| {
                            credit.status.as_deref().unwrap_or("available") == "available"
                        })
                        .collect();
                }
            }
        }

        Ok(snapshot)
    }

    /// Fetch saved Codex rate-limit reset credits from `GET /wham/rate-limit-reset-credits`.
    pub async fn fetch_codex_reset_credits(&self) -> Result<CodexResetCreditList, OpenAiError> {
        let req = self.build_codex_reset_credits_request()?;
        let (status, body) = self.execute_json_request(req).await?;
        if !(200..300).contains(&status) {
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&body);
            return Err(OpenAiError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            });
        }
        parse_codex_reset_credits_json(&body)
    }

    /// Redeem one banked Codex rate-limit reset credit via
    /// `POST /wham/rate-limit-reset-credits/consume`.
    pub async fn consume_codex_reset_credit(
        &self,
        credit_id: &str,
        redeem_request_id: &str,
    ) -> Result<CodexResetConsumeResult, OpenAiError> {
        let req = self.build_codex_reset_consume_request(credit_id, redeem_request_id)?;
        let (status, body) = self.execute_json_request(req).await?;
        Ok(codex::parse_codex_reset_consume_json(&body, status))
    }

    async fn execute_json_request(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<(u16, Vec<u8>), OpenAiError> {
        let stream_resp = self
            .http_broker
            .execute_http_stream(req)
            .await
            .map_err(OpenAiError::Broker)?;
        let status = stream_resp.status;
        let body = ResponseBody::new(stream_resp);
        let bytes = if (200..300).contains(&status) {
            body.read_to_end().await.map_err(OpenAiError::Broker)?
        } else {
            body.read_error_body().await
        };
        if bytes.len() > MAX_QUOTA_RESPONSE_BYTES {
            return Err(OpenAiError::MalformedResponse(format!(
                "quota response length {} exceeds maximum allowed {MAX_QUOTA_RESPONSE_BYTES} bytes",
                bytes.len()
            )));
        }
        Ok((status, bytes))
    }

    fn wrap_broker_request(
        &self,
        method: &str,
        url: String,
        has_json_body: bool,
        body: Vec<u8>,
    ) -> HttpBrokerRequest {
        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if has_json_body {
            headers.insert("content-type".to_owned(), "application/json".to_owned());
        }
        if let Some(ref account_id) = self.config.chatgpt_account_id {
            headers.insert(
                codex_headers::ACCOUNT_ID.to_owned(),
                account_id.as_str().to_owned(),
            );
        }
        let epochs = self.epoch_provider.current_epochs();
        HttpBrokerRequest {
            method: method.to_owned(),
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
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        }
    }
}

fn validate_reset_token(field: &str, raw: &str) -> Result<String, OpenAiError> {
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} must not contain ASCII control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_RESET_TOKEN_BYTES {
        return Err(OpenAiError::InvalidConfig(format!(
            "{field} length must be 1..={MAX_RESET_TOKEN_BYTES} bytes"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Evaluate utilization status from a normalized `used_fraction` (`0.0..=1.0`).
///
/// Mirrors `oh-my-soup` `usageStatus`: `>= 1.0` -> `Exhausted` (downgraded to `Warning` when the
/// backend explicitly allowed the request or covers overage with credits), `>= 0.9` -> `Warning`,
/// otherwise `Ok`.
pub(super) fn evaluate_quota_status(
    used_fraction: Option<f64>,
    explicitly_allowed: bool,
) -> QuotaStatus {
    let Some(fraction) = used_fraction.filter(|val| val.is_finite()) else {
        return QuotaStatus::Unknown;
    };
    if fraction >= 1.0 {
        if explicitly_allowed {
            QuotaStatus::Warning
        } else {
            QuotaStatus::Exhausted
        }
    } else if fraction >= 0.9 {
        QuotaStatus::Warning
    } else {
        QuotaStatus::Ok
    }
}

/// Format a window duration in seconds into a stable `(id, label)` pair (`"5h"` / `"5 hours"`,
/// `"7d"` / `"7 days"`).
pub(super) fn format_window_duration_label(seconds: u64) -> (String, String) {
    const DAY_SECONDS: u64 = 86_400;
    const HOUR_SECONDS: u64 = 3_600;
    if seconds >= DAY_SECONDS {
        let days = seconds.saturating_add(DAY_SECONDS / 2) / DAY_SECONDS;
        let days = days.max(1);
        let suffix = if days == 1 { "day" } else { "days" };
        (format!("{days}d"), format!("{days} {suffix}"))
    } else {
        let hours = seconds.saturating_add(HOUR_SECONDS / 2) / HOUR_SECONDS;
        let hours = hours.max(1);
        let suffix = if hours == 1 { "hour" } else { "hours" };
        (format!("{hours}h"), format!("{hours} {suffix}"))
    }
}
