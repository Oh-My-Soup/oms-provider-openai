//! Brokered `~/.oms/agent/{config.yml, models.yml}` live model catalog loader with
//! pure-Rust indentation-aware YAML parsing, secret-isolated [`ScopedHttpCredentialBroker`]
//! registration, [`StreamingLiteralRedactor`] construction, and environment fallback
//! (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OMS_MODEL`).
//!
//! # Security Invariants (`R19`, `B5`)
//! - Raw `apiKey` values from `models.yml` or `OPENAI_API_KEY` are registered directly into
//!   [`ScopedHttpCredentialBroker`] (bound to `canonical_origin(endpoint_url)` + endpoint path
//!   with [`RedirectPolicy::DenyAll`]) and [`ProtectedSecret`] / [`StreamingLiteralRedactor`].
//! - [`ResolvedLiveModelProfile`] holds **only** an opaque [`SecretHandleId`] (zero raw secret
//!   fields) and implements a custom [`fmt::Debug`] printing `"<redacted>"`.
//! - YAML parse diagnostics report line numbers and structural errors only, never echoing raw
//!   source lines that might contain credentials.

use std::{
    fmt, fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    str::FromStr,
    sync::Arc,
};

use oms_contracts::{ProviderAccountAffinity, RedirectPolicy, SecretHandleId};
use oms_sdk::HttpCredentialBroker;
use oms_security_runtime::{
    BrokerSecretEntry, DEFAULT_MAX_PATTERN_BYTES, LiveEpochFence, MIN_REDACTED_KEY_BYTES,
    ProtectedSecret, ScopedHttpCredentialBroker, StreamingLiteralRedactor, canonical_origin,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};
use url::Url;

use crate::{
    completions::{
        AnyOpenAiProvider, ChatCompletionsCompat, MaxTokensField, OpenAiApiKind,
        OpenAiChatCompletionsConfig, OpenAiChatCompletionsProvider,
        resolve_chat_completions_endpoint, resolve_responses_endpoint,
    },
    config::{EpochProvider, EpochSnapshot, OpenAiResponsesConfig},
    error::OpenAiError,
    provider::OpenAiResponsesProvider,
};

/// Default context window (tokens) when omitted from `models.yml` or discovered via env vars.
pub const DEFAULT_CATALOG_CONTEXT_WINDOW_TOKENS: u64 = 128_000;

/// Default max output tokens when omitted from `models.yml` or discovered via env vars.
pub const DEFAULT_CATALOG_MAX_OUTPUT_TOKENS: u64 = 16_384;

/// Default base URL used for environment-variable fallback when `OPENAI_BASE_URL` is unset.
pub const DEFAULT_ENV_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";

/// Default model role spec used for environment-variable fallback when `OMS_MODEL` is unset.
pub const DEFAULT_ENV_MODEL_SPEC: &str = "openai/gpt-5.4:high";

const KNOWN_THINKING_EFFORTS: &[&str] = &[
    "none", "off", "minimal", "low", "medium", "high", "xhigh", "max",
];

/// Secret-safe resolved live model profile discovered from `~/.oms/agent/{config.yml, models.yml}`
/// or environment fallback (`OPENAI_API_KEY` + `OPENAI_BASE_URL` / `OMS_MODEL`).
///
/// Never stores raw API keys; holds only an opaque [`SecretHandleId`] registered inside the
/// companion [`ScopedHttpCredentialBroker`].
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedLiveModelProfile {
    pub provider_id: String,
    pub model_id: String,
    pub display_name: String,
    pub thinking_effort: String,
    pub context_window_tokens: u64,
    pub max_output_tokens: u64,
    pub api_kind: OpenAiApiKind,
    pub endpoint_url: String,
    pub compat: ChatCompletionsCompat,
    pub secret_handle: SecretHandleId,
}

impl fmt::Debug for ResolvedLiveModelProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedLiveModelProfile")
            .field("provider_id", &self.provider_id)
            .field("model_id", &self.model_id)
            .field("display_name", &self.display_name)
            .field("thinking_effort", &self.thinking_effort)
            .field("context_window_tokens", &self.context_window_tokens)
            .field("max_output_tokens", &self.max_output_tokens)
            .field("api_kind", &self.api_kind)
            .field("endpoint_url", &self.endpoint_url)
            .field("compat", &self.compat)
            .field("secret_handle", &self.secret_handle)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl ResolvedLiveModelProfile {
    /// Derive a bounded [`ProviderAccountAffinity`] scoped to `provider_id`.
    pub fn account_affinity(&self) -> Result<ProviderAccountAffinity, OpenAiError> {
        let sanitized = sanitize_bounded_id(&format!("oms-catalog-{}", self.provider_id));
        Ok(ProviderAccountAffinity::new(sanitized)?)
    }

    /// Build a validated [`OpenAiChatCompletionsConfig`] from this resolved profile.
    pub fn to_chat_completions_config(&self) -> Result<OpenAiChatCompletionsConfig, OpenAiError> {
        let max_out = u32::try_from(self.max_output_tokens).unwrap_or(u32::MAX);
        let mut cfg = OpenAiChatCompletionsConfig::new(
            self.endpoint_url.clone(),
            self.model_id.clone(),
            self.account_affinity()?,
            self.secret_handle.clone(),
        )
        .with_compat(self.compat.clone())
        .with_max_output_tokens(max_out)
        .with_redirect_policy(RedirectPolicy::DenyAll);

        if !self.thinking_effort.trim().is_empty() {
            // Preserve catalog-defined `self.compat` verbatim (including `supportsReasoningEffort: false`)
            // rather than auto-enabling reasoning_effort on catalog entries that did not opt in.
            cfg.reasoning_effort = Some(self.thinking_effort.trim().to_owned());
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Build a validated [`OpenAiResponsesConfig`] from this resolved profile.
    pub fn to_responses_config(&self) -> Result<OpenAiResponsesConfig, OpenAiError> {
        let max_out = u32::try_from(self.max_output_tokens).unwrap_or(u32::MAX);
        let mut cfg = OpenAiResponsesConfig::new(
            self.endpoint_url.clone(),
            self.model_id.clone(),
            self.account_affinity()?,
            self.secret_handle.clone(),
        )
        .with_max_output_tokens(max_out)
        .with_redirect_policy(RedirectPolicy::DenyAll);
        if !self.thinking_effort.trim().is_empty() {
            cfg = cfg.with_reasoning_effort(self.thinking_effort.trim());
        }
        cfg.validate()?;
        Ok(cfg)
    }

    /// Instantiate the matching [`AnyOpenAiProvider`] (`Responses` or `ChatCompletions`)
    /// over a caller-supplied [`HttpCredentialBroker`].
    pub fn build_provider(
        &self,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<AnyOpenAiProvider, OpenAiError> {
        match self.api_kind {
            OpenAiApiKind::ChatCompletions => {
                let cfg = self.to_chat_completions_config()?;
                let provider = OpenAiChatCompletionsProvider::new(cfg, http_broker)?;
                Ok(AnyOpenAiProvider::ChatCompletions(provider))
            }
            OpenAiApiKind::Responses => {
                let cfg = self.to_responses_config()?;
                let provider = OpenAiResponsesProvider::new(cfg, http_broker)?;
                Ok(AnyOpenAiProvider::Responses(provider))
            }
        }
    }
}

/// Complete brokered bundle returned when loading `~/.oms/agent/{config.yml, models.yml}`
/// or environment fallback credentials.
pub struct LoadedLiveModelProfile {
    pub profile: ResolvedLiveModelProfile,
    pub http_broker: Arc<ScopedHttpCredentialBroker>,
    pub redactor: StreamingLiteralRedactor,
    pub protected_secret: ProtectedSecret,
    pub epochs: LiveEpochFence,
}

impl fmt::Debug for LoadedLiveModelProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedLiveModelProfile")
            .field("profile", &self.profile)
            .field("http_broker", &self.http_broker)
            .field("redactor", &self.redactor)
            .field("protected_secret", &"<redacted>")
            .field("epochs", &self.epochs)
            .finish()
    }
}

#[derive(Clone)]
struct LiveFenceEpochBridge {
    fence: LiveEpochFence,
}

impl EpochProvider for LiveFenceEpochBridge {
    fn current_epochs(&self) -> EpochSnapshot {
        let snap = self.fence.current();
        EpochSnapshot {
            lease_epoch: snap.lease_epoch,
            policy_epoch: snap.policy_epoch,
            capability_epoch: snap.capability_epoch,
        }
    }
}

impl LoadedLiveModelProfile {
    /// Construct a ready-to-stream [`AnyOpenAiProvider`] wired to this bundle's
    /// [`ScopedHttpCredentialBroker`] and [`LiveEpochFence`].
    pub fn build_provider(&self) -> Result<AnyOpenAiProvider, OpenAiError> {
        let epoch_bridge: Arc<dyn EpochProvider> = Arc::new(LiveFenceEpochBridge {
            fence: self.epochs.clone(),
        });
        let broker: Arc<dyn HttpCredentialBroker> = Arc::clone(&self.http_broker) as _;
        match self.profile.api_kind {
            OpenAiApiKind::ChatCompletions => {
                let cfg = self.profile.to_chat_completions_config()?;
                let provider = OpenAiChatCompletionsProvider::new(cfg, broker)?
                    .with_epoch_provider(epoch_bridge);
                Ok(AnyOpenAiProvider::ChatCompletions(provider))
            }
            OpenAiApiKind::Responses => {
                let cfg = self.profile.to_responses_config()?;
                let provider =
                    OpenAiResponsesProvider::new(cfg, broker)?.with_epoch_provider(epoch_bridge);
                Ok(AnyOpenAiProvider::Responses(provider))
            }
        }
    }
}

/// Resolve the default user `~/.oms/agent` directory (`$OMS_AGENT_DIR` if set, otherwise `$HOME/.oms/agent`).
pub fn default_oms_agent_dir() -> Option<PathBuf> {
    if let Ok(custom) = std::env::var("OMS_AGENT_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    let home = std::env::var("HOME").ok()?;
    let trimmed = home.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(PathBuf::from(trimmed).join(".oms").join("agent"))
}

/// Discover and broker the user's default live model from `~/.oms/agent/{config.yml, models.yml}`,
/// automatically falling back to `OPENAI_API_KEY` + `OPENAI_BASE_URL` / `OMS_MODEL` when
/// `~/.oms/agent/models.yml` is absent.
pub fn load_default_oms_live_model(
    epochs: Option<LiveEpochFence>,
) -> Result<LoadedLiveModelProfile, OpenAiError> {
    if let Some(agent_dir) = default_oms_agent_dir() {
        load_live_model_from_agent_dir(&agent_dir, None, epochs)
    } else {
        load_live_model_from_files(None, None, None, epochs, |name| std::env::var(name).ok())
    }
}

/// Load and broker a live model profile from an `agent_dir` containing `config.yml` and `models.yml`
/// (falling back to process environment variables `OPENAI_API_KEY` + `OPENAI_BASE_URL` / `OMS_MODEL`
/// when `models.yml` does not exist).
pub fn load_live_model_from_agent_dir(
    agent_dir: &Path,
    role_or_spec_override: Option<&str>,
    epochs: Option<LiveEpochFence>,
) -> Result<LoadedLiveModelProfile, OpenAiError> {
    load_live_model_from_agent_dir_with_env(agent_dir, role_or_spec_override, epochs, |name| {
        std::env::var(name).ok()
    })
}

/// Deterministic variant of [`load_live_model_from_agent_dir`] accepting an injected environment
/// lookup closure.
pub fn load_live_model_from_agent_dir_with_env<F>(
    agent_dir: &Path,
    role_or_spec_override: Option<&str>,
    epochs: Option<LiveEpochFence>,
    env_lookup: F,
) -> Result<LoadedLiveModelProfile, OpenAiError>
where
    F: Fn(&str) -> Option<String>,
{
    let config_path = agent_dir.join("config.yml");
    let models_path = agent_dir.join("models.yml");
    load_live_model_from_files(
        Some(config_path.as_path()),
        Some(models_path.as_path()),
        role_or_spec_override,
        epochs,
        env_lookup,
    )
}

/// Load and broker a live model profile from explicit `config.yml` / `models.yml` paths,
/// falling back to `env_lookup` (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OMS_MODEL`, `OMS_OPENAI_API`)
/// when `models.yml` is absent.
pub fn load_live_model_from_files<F>(
    config_yml_path: Option<&Path>,
    models_yml_path: Option<&Path>,
    role_or_spec_override: Option<&str>,
    epochs: Option<LiveEpochFence>,
    env_lookup: F,
) -> Result<LoadedLiveModelProfile, OpenAiError>
where
    F: Fn(&str) -> Option<String>,
{
    let config_yaml_opt = match config_yml_path {
        Some(path) => read_optional_regular_file(path)?,
        None => None,
    };
    let models_yaml_opt = match models_yml_path {
        Some(path) => read_optional_regular_file(path)?,
        None => None,
    };

    if let Some(ref models_yaml) = models_yaml_opt {
        load_live_model_from_yaml_with_env(
            config_yaml_opt.as_deref(),
            models_yaml,
            role_or_spec_override,
            epochs,
            &env_lookup,
        )
    } else {
        load_live_model_from_env_only(
            config_yaml_opt.as_deref(),
            role_or_spec_override,
            epochs,
            &env_lookup,
        )
    }
}

/// Parse in-memory `config.yml` and `models.yml` YAML strings and register the resolved provider
/// `apiKey` directly into a fresh [`ScopedHttpCredentialBroker`] + [`StreamingLiteralRedactor`].
pub fn load_live_model_from_yaml_strs(
    config_yaml: Option<&str>,
    models_yaml: &str,
    role_or_spec_override: Option<&str>,
    epochs: Option<LiveEpochFence>,
) -> Result<LoadedLiveModelProfile, OpenAiError> {
    load_live_model_from_yaml_with_env(
        config_yaml,
        models_yaml,
        role_or_spec_override,
        epochs,
        &|name| std::env::var(name).ok(),
    )
}

fn read_optional_regular_file(path: &Path) -> Result<Option<String>, OpenAiError> {
    let meta = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(OpenAiError::InvalidConfig(format!(
                "failed to stat `{}`: {error}",
                path.display()
            )));
        }
    };
    if meta.file_type().is_symlink() {
        return Err(OpenAiError::InvalidConfig(format!(
            "refusing to read symlinked configuration file `{}`",
            path.display()
        )));
    }
    if !meta.is_file() {
        return Err(OpenAiError::InvalidConfig(format!(
            "configuration path `{}` is not a regular file",
            path.display()
        )));
    }
    let content = fs::read_to_string(path).map_err(|error| {
        OpenAiError::InvalidConfig(format!("failed to read `{}`: {error}", path.display()))
    })?;
    Ok(Some(content))
}

fn load_live_model_from_yaml_with_env<F>(
    config_yaml: Option<&str>,
    models_yaml: &str,
    role_or_spec_override: Option<&str>,
    epochs: Option<LiveEpochFence>,
    env_lookup: &F,
) -> Result<LoadedLiveModelProfile, OpenAiError>
where
    F: Fn(&str) -> Option<String>,
{
    let config_doc = match config_yaml {
        Some(raw) if !raw.trim().is_empty() => Some(parse_yaml_to_json(raw)?),
        _ => None,
    };
    let models_doc = parse_yaml_to_json(models_yaml)?;

    let providers_obj = models_doc
        .get("providers")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            OpenAiError::InvalidConfig(
                "models.yml must contain a top-level `providers` mapping".to_owned(),
            )
        })?;
    if providers_obj.is_empty() {
        return Err(OpenAiError::InvalidConfig(
            "models.yml `providers` mapping must not be empty".to_owned(),
        ));
    }

    // Determine target role selector:
    // 1. Explicit `role_or_spec_override` (either role name like `"default"` or `"provider/model:effort"`)
    // 2. `config.yml` `modelRoles.default`
    // 3. `OMS_MODEL` environment variable
    // 4. First provider / first model in `models.yml`.
    let raw_selector =
        resolve_target_selector(config_doc.as_ref(), role_or_spec_override, env_lookup);

    let (provider_id, provider_val, model_val, explicit_effort) = match raw_selector {
        Some(ref spec) => select_provider_and_model(providers_obj, spec)?,
        None => select_first_provider_and_model(providers_obj)?,
    };

    let model_id = model_val
        .get("id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            OpenAiError::InvalidConfig(format!(
                "provider `{provider_id}` contains a model entry missing a non-empty `id`"
            ))
        })?
        .to_owned();

    let display_name = model_val
        .get("name")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(&model_id)
        .to_owned();

    let context_window_tokens = model_val
        .get("contextWindow")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_CATALOG_CONTEXT_WINDOW_TOKENS);

    let max_output_tokens = model_val
        .get("maxTokens")
        .and_then(Value::as_u64)
        .unwrap_or(DEFAULT_CATALOG_MAX_OUTPUT_TOKENS);

    let thinking_effort = match explicit_effort {
        Some(eff) => eff,
        None => infer_default_thinking_effort(model_val),
    };

    let base_url = provider_val
        .get("baseUrl")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            OpenAiError::InvalidConfig(format!(
                "provider `{provider_id}` in models.yml is missing a non-empty `baseUrl`"
            ))
        })?;

    let api_str = model_val
        .get("api")
        .and_then(Value::as_str)
        .or_else(|| provider_val.get("api").and_then(Value::as_str))
        .map(str::trim)
        .filter(|value| !value.is_empty());

    let api_kind = parse_api_kind(api_str, base_url)?;
    let endpoint_url = match api_kind {
        OpenAiApiKind::ChatCompletions => resolve_chat_completions_endpoint(base_url),
        OpenAiApiKind::Responses => resolve_responses_endpoint(base_url),
    };

    let mut compat = ChatCompletionsCompat::default();
    if let Some(p_compat) = provider_val.get("compat") {
        apply_compat_overlay(&mut compat, p_compat)?;
    }
    if let Some(m_compat) = model_val.get("compat") {
        apply_compat_overlay(&mut compat, m_compat)?;
    }

    let api_key = resolve_provider_api_key(provider_id, provider_val, env_lookup)?;

    register_brokered_profile(
        ResolvedProfileMetadata {
            provider_id: provider_id.to_owned(),
            model_id,
            display_name,
            thinking_effort,
            context_window_tokens,
            max_output_tokens,
            api_kind,
            endpoint_url,
            compat,
        },
        api_key,
        epochs,
    )
}

fn load_live_model_from_env_only<F>(
    config_yaml: Option<&str>,
    role_or_spec_override: Option<&str>,
    epochs: Option<LiveEpochFence>,
    env_lookup: &F,
) -> Result<LoadedLiveModelProfile, OpenAiError>
where
    F: Fn(&str) -> Option<String>,
{
    let api_key = env_lookup("OPENAI_API_KEY")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            OpenAiError::InvalidConfig(
                "neither ~/.oms/agent/models.yml nor non-empty OPENAI_API_KEY environment variable was found"
                    .to_owned(),
            )
        })?;

    let config_doc = match config_yaml {
        Some(raw) if !raw.trim().is_empty() => Some(parse_yaml_to_json(raw)?),
        _ => None,
    };

    let base_url = env_lookup("OPENAI_BASE_URL")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_ENV_OPENAI_BASE_URL.to_owned());

    let raw_spec = resolve_target_selector(config_doc.as_ref(), role_or_spec_override, env_lookup)
        .unwrap_or_else(|| DEFAULT_ENV_MODEL_SPEC.to_owned());

    let (provider_id, model_and_effort) = match raw_spec.split_once('/') {
        Some((prefix, rest)) if !prefix.trim().is_empty() && !rest.trim().is_empty() => {
            (prefix.trim().to_owned(), rest.trim())
        }
        _ => ("openai".to_owned(), raw_spec.trim()),
    };

    let (model_id, thinking_effort) = split_model_and_effort(model_and_effort, None);
    let explicit_api = env_lookup("OMS_OPENAI_API");
    let api_kind = parse_api_kind(explicit_api.as_deref(), &base_url)?;
    let endpoint_url = match api_kind {
        OpenAiApiKind::ChatCompletions => resolve_chat_completions_endpoint(&base_url),
        OpenAiApiKind::Responses => resolve_responses_endpoint(&base_url),
    };

    let is_official_openai = base_url.contains("api.openai.com");
    let compat = if is_official_openai {
        ChatCompletionsCompat::strict_openai().with_supports_reasoning_effort(true)
    } else {
        ChatCompletionsCompat::default().with_supports_reasoning_effort(true)
    };

    let effort_str = thinking_effort.unwrap_or_else(|| "high".to_owned());
    let display_name = format!("{model_id} ({provider_id})");

    register_brokered_profile(
        ResolvedProfileMetadata {
            provider_id,
            model_id,
            display_name,
            thinking_effort: effort_str,
            context_window_tokens: DEFAULT_CATALOG_CONTEXT_WINDOW_TOKENS,
            max_output_tokens: DEFAULT_CATALOG_MAX_OUTPUT_TOKENS,
            api_kind,
            endpoint_url,
            compat,
        },
        api_key,
        epochs,
    )
}

struct ResolvedProfileMetadata {
    provider_id: String,
    model_id: String,
    display_name: String,
    thinking_effort: String,
    context_window_tokens: u64,
    max_output_tokens: u64,
    api_kind: OpenAiApiKind,
    endpoint_url: String,
    compat: ChatCompletionsCompat,
}

fn register_brokered_profile(
    meta: ResolvedProfileMetadata,
    api_key: String,
    epochs: Option<LiveEpochFence>,
) -> Result<LoadedLiveModelProfile, OpenAiError> {
    if api_key.trim().is_empty() {
        return Err(OpenAiError::InvalidConfig(
            "provider apiKey must not be empty".to_owned(),
        ));
    }

    let parsed_url = Url::parse(&meta.endpoint_url).map_err(|error| {
        OpenAiError::InvalidConfig(format!(
            "invalid resolved endpoint URL `{}`: {error}",
            meta.endpoint_url
        ))
    })?;
    let origin = canonical_origin(&parsed_url)?;
    let allowed_paths = if parsed_url.path().starts_with('/') && !parsed_url.path().is_empty() {
        vec![parsed_url.path().to_owned()]
    } else {
        Vec::new()
    };

    let handle_name = sanitize_bounded_id(&format!("oms-catalog-{}-api-key", meta.provider_id));
    let secret_handle = SecretHandleId::new(handle_name)?;

    let protected_secret = ProtectedSecret::new(
        secret_handle.as_str(),
        api_key.as_bytes().to_vec(),
        b"[REDACTED]".to_vec(),
    );
    let max_pattern_bytes = DEFAULT_MAX_PATTERN_BYTES.max(api_key.len());
    let redaction_rules = if api_key.len() < MIN_REDACTED_KEY_BYTES {
        Vec::new()
    } else {
        vec![protected_secret.clone()]
    };
    let redactor =
        StreamingLiteralRedactor::new(redaction_rules, max_pattern_bytes).map_err(|error| {
            OpenAiError::InvalidConfig(format!("failed to construct secret redactor: {error}"))
        })?;

    let fence = epochs.unwrap_or_default();
    let broker = ScopedHttpCredentialBroker::new(fence.clone())?.with_redactor(redactor.clone());
    broker.register_secret(BrokerSecretEntry::new(
        secret_handle.clone(),
        api_key,
        vec![origin],
        allowed_paths,
    )?)?;

    let profile = ResolvedLiveModelProfile {
        provider_id: meta.provider_id,
        model_id: meta.model_id,
        display_name: meta.display_name,
        thinking_effort: meta.thinking_effort,
        context_window_tokens: meta.context_window_tokens,
        max_output_tokens: meta.max_output_tokens,
        api_kind: meta.api_kind,
        endpoint_url: meta.endpoint_url,
        compat: meta.compat,
        secret_handle,
    };

    Ok(LoadedLiveModelProfile {
        profile,
        http_broker: Arc::new(broker),
        redactor,
        protected_secret,
        epochs: fence,
    })
}

fn resolve_target_selector<F>(
    config_doc: Option<&Value>,
    role_or_spec_override: Option<&str>,
    env_lookup: &F,
) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    let roles_map = config_doc
        .and_then(|doc| doc.get("modelRoles"))
        .and_then(Value::as_object);

    if let Some(ov) = role_or_spec_override
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        // Check if override names a role in `config.yml` `modelRoles.<role>` first!
        if let Some(mapped) = roles_map
            .and_then(|table| table.get(ov))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            return Some(mapped.to_owned());
        }
        return Some(ov.to_owned());
    }

    if let Some(default_role) = roles_map
        .and_then(|table| table.get("default"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        return Some(default_role.to_owned());
    }

    env_lookup("OMS_MODEL")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn select_provider_and_model<'a>(
    providers_obj: &'a Map<String, Value>,
    spec: &str,
) -> Result<(&'a str, &'a Value, &'a Value, Option<String>), OpenAiError> {
    if let Some((prov_raw, rest_raw)) = spec.split_once('/') {
        let prov_id = prov_raw.trim();
        let rest = rest_raw.trim();
        let (provider_key, prov_val) = providers_obj.get_key_value(prov_id).ok_or_else(|| {
            OpenAiError::InvalidConfig(format!(
                "provider `{prov_id}` referenced by model selector `{spec}` was not found in models.yml"
            ))
        })?;
        let models_arr = prov_val
            .get("models")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                OpenAiError::InvalidConfig(format!(
                    "provider `{prov_id}` in models.yml is missing a `models` sequence"
                ))
            })?;

        let (model_id, effort_opt) = split_model_and_effort(rest, Some(models_arr));
        let model_val = models_arr
            .iter()
            .find(|model| {
                model.get("id").and_then(Value::as_str).map(str::trim) == Some(model_id.as_str())
            })
            .ok_or_else(|| {
                OpenAiError::InvalidConfig(format!(
                    "model `{model_id}` under provider `{prov_id}` was not found in models.yml"
                ))
            })?;

        return Ok((provider_key.as_str(), prov_val, model_val, effort_opt));
    }

    // Unqualified `model[:effort]` selector: search across providers in order.
    for (prov_key, prov_val) in providers_obj {
        let Some(models_arr) = prov_val.get("models").and_then(Value::as_array) else {
            continue;
        };
        let (model_id, effort_opt) = split_model_and_effort(spec.trim(), Some(models_arr));
        if let Some(model_val) = models_arr.iter().find(|model| {
            model.get("id").and_then(Value::as_str).map(str::trim) == Some(model_id.as_str())
        }) {
            return Ok((prov_key.as_str(), prov_val, model_val, effort_opt));
        }
    }

    Err(OpenAiError::InvalidConfig(format!(
        "model selector `{spec}` did not match any configured model in models.yml"
    )))
}

fn select_first_provider_and_model(
    providers_obj: &Map<String, Value>,
) -> Result<(&str, &Value, &Value, Option<String>), OpenAiError> {
    for (prov_key, prov_val) in providers_obj {
        if let Some(models_arr) = prov_val.get("models").and_then(Value::as_array) {
            if let Some(first_model) = models_arr.first() {
                return Ok((prov_key.as_str(), prov_val, first_model, None));
            }
        }
    }
    Err(OpenAiError::InvalidConfig(
        "models.yml contains zero model entries under `providers`".to_owned(),
    ))
}

fn split_model_and_effort(
    raw: &str,
    models_in_provider: Option<&Vec<Value>>,
) -> (String, Option<String>) {
    let trimmed = raw.trim();
    // If the unsplit string matches an exact model `id`, never split off a `:tag` suffix.
    if let Some(models) = models_in_provider {
        let exact_exists = models
            .iter()
            .any(|model| model.get("id").and_then(Value::as_str).map(str::trim) == Some(trimmed));
        if exact_exists {
            return (trimmed.to_owned(), None);
        }
    }

    if let Some((before, suffix)) = trimmed.rsplit_once(':') {
        let suffix_lower = suffix.trim().to_ascii_lowercase();
        if !before.trim().is_empty() && KNOWN_THINKING_EFFORTS.contains(&suffix_lower.as_str()) {
            return (before.trim().to_owned(), Some(suffix_lower));
        }
    }

    (trimmed.to_owned(), None)
}

fn infer_default_thinking_effort(model_val: &Value) -> String {
    let reasoning = model_val
        .get("reasoning")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !reasoning {
        return "none".to_owned();
    }
    if let Some(efforts) = model_val
        .pointer("/thinking/efforts")
        .and_then(Value::as_array)
    {
        let strs: Vec<&str> = efforts.iter().filter_map(Value::as_str).collect();
        if strs.contains(&"high") {
            return "high".to_owned();
        }
        if let Some(last) = strs.last() {
            return (*last).to_owned();
        }
    }
    "high".to_owned()
}

fn parse_api_kind(api_str: Option<&str>, base_url: &str) -> Result<OpenAiApiKind, OpenAiError> {
    match api_str {
        Some("openai-completions" | "openai-chat-completions" | "chat-completions") => {
            Ok(OpenAiApiKind::ChatCompletions)
        }
        Some("openai-responses" | "openai-codex-responses" | "responses") => {
            Ok(OpenAiApiKind::Responses)
        }
        Some(other) => Err(OpenAiError::InvalidConfig(format!(
            "unsupported OpenAI catalog `api` value `{other}`; expected `openai-completions` or `openai-responses`"
        ))),
        None => {
            if base_url
                .trim()
                .trim_end_matches('/')
                .ends_with("/responses")
            {
                Ok(OpenAiApiKind::Responses)
            } else {
                Ok(OpenAiApiKind::ChatCompletions)
            }
        }
    }
}

fn apply_compat_overlay(
    compat: &mut ChatCompletionsCompat,
    overlay: &Value,
) -> Result<(), OpenAiError> {
    let Some(obj) = overlay.as_object() else {
        return Ok(());
    };

    if let Some(value) = obj.get("supportsDeveloperRole").and_then(Value::as_bool) {
        compat.supports_developer_role = value;
    }
    if let Some(value) = obj.get("supportsReasoningEffort").and_then(Value::as_bool) {
        compat.set_supports_reasoning_effort(value);
    }
    if let Some(value) = obj.get("includeReasoningEffort").and_then(Value::as_bool) {
        compat.set_include_reasoning_effort(value);
    }
    if let Some(value) = obj.get("thinkingFormat").and_then(Value::as_str) {
        let trimmed = value.trim();
        compat.thinking_format = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        };
    }
    if let Some(value) = obj
        .get("qwenTemplateReasoningEffort")
        .and_then(Value::as_bool)
    {
        compat.qwen_template_reasoning_effort = value;
    }
    if let Some(value) = obj.get("qwenPreserveThinking").and_then(Value::as_bool) {
        compat.qwen_preserve_thinking = value;
    }
    if let Some(value) = obj.get("stripThinkingHistory").and_then(Value::as_bool) {
        compat.strip_thinking_history = value;
    }
    if let Some(value) = obj.get("supportsStore").and_then(Value::as_bool) {
        compat.supports_store = value;
    }
    if let Some(value) = obj.get("maxTokensField").and_then(Value::as_str) {
        compat.max_tokens_field = MaxTokensField::from_str(value)?;
    }

    Ok(())
}

fn resolve_provider_api_key<F>(
    provider_id: &str,
    provider_val: &Value,
    env_lookup: &F,
) -> Result<String, OpenAiError>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(raw_key) = provider_val.get("apiKey").and_then(Value::as_str) {
        let trimmed = raw_key.trim();
        if let Some(env_var) = trimmed
            .strip_prefix("${")
            .and_then(|value| value.strip_suffix('}'))
            .or_else(|| trimmed.strip_prefix('$'))
        {
            let var_name = env_var.trim();
            if !var_name.is_empty()
                && var_name
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            {
                if let Some(resolved) = env_lookup(var_name)
                    .map(|value| value.trim().to_owned())
                    .filter(|value| !value.is_empty())
                {
                    return Ok(resolved);
                }
                return Err(OpenAiError::InvalidConfig(format!(
                    "environment variable `{var_name}` referenced by provider `{provider_id}` apiKey is unset or empty"
                )));
            }
        }
        if !trimmed.is_empty() {
            return Ok(trimmed.to_owned());
        }
    }

    if let Some(fallback_env) = env_lookup("OPENAI_API_KEY")
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
    {
        return Ok(fallback_env);
    }

    Err(OpenAiError::InvalidConfig(format!(
        "provider `{provider_id}` in models.yml has no non-empty `apiKey` (and OPENAI_API_KEY is unset)"
    )))
}

fn sanitize_bounded_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(200));
    for ch in raw.chars() {
        if out.len() >= 200 {
            break;
        }
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | ':') {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    if out.is_empty() {
        "oms-catalog-default".to_owned()
    } else {
        out
    }
}

// ============================================================================
// Pure-Rust Indentation-Aware + Flow YAML Subset Parser (`YAML -> Value`)
// ============================================================================

#[derive(Debug, Clone)]
struct YamlLine {
    line_no: usize,
    indent: usize,
    content: String,
}

/// Parse an indentation-structured (and/or inline flow) YAML document into a [`serde_json::Value`].
///
/// Supports nested mappings, block sequences (`- scalar`, `- key: val`, indentless sequences),
/// inline flow sequences (`[...]`) and flow mappings (`{...}`), quoted strings with escapes,
/// unquoted strings containing colons (e.g. URLs and `provider/model:effort`), booleans, nulls,
/// integers/floats, and `#` comments. Block scalars (`|`, `|-`, `>`, `>-`) keep the relative
/// indentation of deeper lines, but blank lines and `#` comments inside them are dropped.
///
/// Never echoes raw line contents in error messages so malformed secret lines cannot leak.
pub fn parse_yaml_to_json(yaml_src: &str) -> Result<Value, OpenAiError> {
    let src = yaml_src.strip_prefix('\u{feff}').unwrap_or(yaml_src);
    let normalized = src.replace("\r\n", "\n").replace('\r', "\n");

    let mut lines: Vec<YamlLine> = Vec::new();
    for (idx, raw_line) in normalized.split('\n').enumerate() {
        let line_no = idx + 1;
        let without_comment = strip_yaml_comment(raw_line);
        if without_comment.trim().is_empty() {
            continue;
        }

        let mut indent = 0usize;
        for byte in without_comment.bytes() {
            if byte == b' ' {
                indent += 1;
            } else if byte == b'\t' {
                return Err(OpenAiError::InvalidConfig(format!(
                    "YAML tab indentation is not permitted at line {line_no}"
                )));
            } else {
                break;
            }
        }

        let content = without_comment.trim_start_matches(' ').trim_end();
        if indent == 0 && (content == "---" || content == "...") {
            continue;
        }
        lines.push(YamlLine {
            line_no,
            indent,
            content: content.to_owned(),
        });
    }

    let Some(first_line) = lines.first() else {
        return Ok(Value::Object(Map::new()));
    };

    let mut pos = 0usize;
    let first_indent = first_line.indent;
    let root = parse_yaml_block(&lines, &mut pos, first_indent)?;
    if let Some(trailing) = lines.get(pos) {
        return Err(OpenAiError::InvalidConfig(format!(
            "unexpected trailing YAML content at line {}",
            trailing.line_no
        )));
    }
    Ok(root)
}

#[expect(
    clippy::string_slice,
    reason = "`i` is the position of an ASCII `#`, so it is a char boundary"
)]
fn strip_yaml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;

    while let Some(&byte) = bytes.get(i) {
        if in_double {
            if byte == b'\\' {
                i += 2;
                continue;
            }
            if byte == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if byte == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }

        match byte {
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'#' if i == 0 || matches!(bytes.get(i - 1), Some(b' ' | b'\t')) => {
                return line[..i].trim_end();
            }
            _ => {}
        }
        i += 1;
    }

    line.trim_end()
}

fn parse_yaml_block(
    lines: &[YamlLine],
    pos: &mut usize,
    expected_indent: usize,
) -> Result<Value, OpenAiError> {
    let Some(first) = lines
        .get(*pos)
        .filter(|line| line.indent >= expected_indent)
    else {
        return Ok(Value::Null);
    };
    if strip_yaml_seq_marker(&first.content).is_some() {
        parse_yaml_sequence(lines, pos, first.indent)
    } else if split_yaml_mapping_line(&first.content, first.line_no)?.is_some() {
        parse_yaml_mapping(lines, pos, first.indent)
    } else {
        *pos += 1;
        parse_yaml_scalar_or_flow(&first.content, first.line_no)
    }
}

fn parse_yaml_mapping(
    lines: &[YamlLine],
    pos: &mut usize,
    map_indent: usize,
) -> Result<Value, OpenAiError> {
    let mut map = Map::new();

    while let Some(line) = lines.get(*pos) {
        if line.indent < map_indent {
            break;
        }
        if line.indent > map_indent {
            return Err(OpenAiError::InvalidConfig(format!(
                "unexpected YAML indentation inside mapping at line {}",
                line.line_no
            )));
        }
        if strip_yaml_seq_marker(&line.content).is_some() {
            break;
        }

        let Some((key, val_str)) = split_yaml_mapping_line(&line.content, line.line_no)? else {
            return Err(OpenAiError::InvalidConfig(format!(
                "expected YAML `key: value` entry at line {}",
                line.line_no
            )));
        };
        let line_no = line.line_no;
        *pos += 1;

        let val = resolve_yaml_rhs_value(lines, pos, map_indent, val_str, line_no)?;
        map.insert(key, val);
    }

    Ok(Value::Object(map))
}

fn parse_yaml_sequence(
    lines: &[YamlLine],
    pos: &mut usize,
    seq_indent: usize,
) -> Result<Value, OpenAiError> {
    let mut arr = Vec::new();

    while let Some(line) = lines.get(*pos) {
        if line.indent < seq_indent {
            break;
        }
        if line.indent > seq_indent {
            return Err(OpenAiError::InvalidConfig(format!(
                "unexpected YAML indentation inside sequence at line {}",
                line.line_no
            )));
        }

        let Some((offset, rest)) = strip_yaml_seq_marker(&line.content) else {
            break;
        };
        let item_col = line.indent + offset;
        let line_no = line.line_no;
        let rest_owned = rest.to_owned();
        *pos += 1;

        if rest_owned.is_empty() {
            if let Some(child) = lines.get(*pos).filter(|next| next.indent > seq_indent) {
                let child_indent = child.indent;
                arr.push(parse_yaml_block(lines, pos, child_indent)?);
            } else {
                arr.push(Value::Null);
            }
            continue;
        }

        if let Some((first_key, first_val_str)) = split_yaml_mapping_line(&rest_owned, line_no)? {
            let mut item_map = Map::new();
            let first_val = resolve_yaml_rhs_value(lines, pos, item_col, first_val_str, line_no)?;
            item_map.insert(first_key, first_val);

            if let Some(sibling) = lines.get(*pos).filter(|next| next.indent > seq_indent) {
                let sibling_indent = sibling.indent;
                let rest_obj = parse_yaml_mapping(lines, pos, sibling_indent)?;
                if let Value::Object(more) = rest_obj {
                    for (key, value) in more {
                        item_map.insert(key, value);
                    }
                }
            }
            arr.push(Value::Object(item_map));
        } else {
            arr.push(parse_yaml_scalar_or_flow(&rest_owned, line_no)?);
        }
    }

    Ok(Value::Array(arr))
}

fn resolve_yaml_rhs_value(
    lines: &[YamlLine],
    pos: &mut usize,
    parent_indent: usize,
    val_str: &str,
    line_no: usize,
) -> Result<Value, OpenAiError> {
    if matches!(val_str, "|" | "|-" | ">" | ">-") {
        let folded = val_str.starts_with('>');
        let keep_trailing = !val_str.ends_with('-');
        let mut joined = String::new();
        let mut block_indent: Option<usize> = None;
        let mut prev_extra_spaces = 0usize;

        while let Some(bl) = lines.get(*pos).filter(|next| next.indent > parent_indent) {
            let base = *block_indent.get_or_insert(bl.indent);
            let extra_spaces = bl.indent.saturating_sub(base);
            if !joined.is_empty() {
                // YAML does not fold the line breaks around a more-indented line.
                let folds = folded && extra_spaces == 0 && prev_extra_spaces == 0;
                joined.push(if folds { ' ' } else { '\n' });
            }
            joined.extend(std::iter::repeat_n(' ', extra_spaces));
            joined.push_str(&bl.content);
            prev_extra_spaces = extra_spaces;
            *pos += 1;
        }
        if keep_trailing && !joined.is_empty() {
            joined.push('\n');
        }
        return Ok(Value::String(joined));
    }

    if !val_str.is_empty() {
        return parse_yaml_scalar_or_flow(val_str, line_no);
    }

    if let Some(next) = lines.get(*pos) {
        if next.indent > parent_indent {
            return parse_yaml_block(lines, pos, next.indent);
        }
        if next.indent == parent_indent && strip_yaml_seq_marker(&next.content).is_some() {
            return parse_yaml_sequence(lines, pos, parent_indent);
        }
    }

    Ok(Value::Null)
}

fn strip_yaml_seq_marker(content: &str) -> Option<(usize, &str)> {
    if content == "-" {
        return Some((1, ""));
    }
    if let Some(after_dash) = content.strip_prefix('-') {
        if after_dash.starts_with(' ') {
            let trimmed = after_dash.trim_start_matches(' ');
            let spaces = after_dash.len() - trimmed.len();
            return Some((1 + spaces, trimmed));
        }
    }
    None
}

#[expect(
    clippy::string_slice,
    reason = "`consumed` is returned by the quoted-prefix parsers on a char boundary, and `i` is the position of an ASCII `:`"
)]
fn split_yaml_mapping_line(
    content: &str,
    line_no: usize,
) -> Result<Option<(String, &str)>, OpenAiError> {
    let trimmed = content.trim();
    if trimmed.is_empty() || trimmed.starts_with('[') || trimmed.starts_with('{') {
        return Ok(None);
    }

    if trimmed.starts_with('"') {
        let (key, consumed) = parse_double_quoted_prefix(trimmed, line_no)?;
        let after_key = trimmed[consumed..].trim_start();
        if let Some(after_colon) = after_key.strip_prefix(':') {
            if after_colon.is_empty() || after_colon.starts_with([' ', '\t']) {
                return Ok(Some((key, after_colon.trim())));
            }
        }
        return Ok(None);
    }

    if trimmed.starts_with('\'') {
        let (key, consumed) = parse_single_quoted_prefix(trimmed, line_no)?;
        let after_key = trimmed[consumed..].trim_start();
        if let Some(after_colon) = after_key.strip_prefix(':') {
            if after_colon.is_empty() || after_colon.starts_with([' ', '\t']) {
                return Ok(Some((key, after_colon.trim())));
            }
        }
        return Ok(None);
    }

    let bytes = trimmed.as_bytes();
    let mut bracket_depth = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;

    while let Some(&byte) = bytes.get(i) {
        if in_double {
            if byte == b'\\' {
                i += 2;
                continue;
            }
            if byte == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if byte == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }

        match byte {
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'[' | b'{' => bracket_depth += 1,
            b']' | b'}' => bracket_depth = bracket_depth.saturating_sub(1),
            b':' if bracket_depth == 0 => {
                let followed_by_space_or_eol =
                    matches!(bytes.get(i + 1), None | Some(b' ' | b'\t'));
                if followed_by_space_or_eol && i > 0 {
                    let key = trimmed[..i].trim().to_owned();
                    let val = trimmed[i + 1..].trim();
                    if !key.is_empty() {
                        return Ok(Some((key, val)));
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }

    Ok(None)
}

#[expect(
    clippy::string_slice,
    reason = "`consumed` is returned by the quoted-prefix parsers on a char boundary"
)]
fn parse_yaml_scalar_or_flow(raw: &str, line_no: usize) -> Result<Value, OpenAiError> {
    let scalar = raw.trim();
    if scalar.is_empty()
        || scalar == "~"
        || scalar == "null"
        || scalar == "Null"
        || scalar == "NULL"
    {
        return Ok(Value::Null);
    }
    if scalar == "true" || scalar == "True" || scalar == "TRUE" {
        return Ok(Value::Bool(true));
    }
    if scalar == "false" || scalar == "False" || scalar == "FALSE" {
        return Ok(Value::Bool(false));
    }

    if scalar.starts_with('"') {
        let (parsed, consumed) = parse_double_quoted_prefix(scalar, line_no)?;
        if !scalar[consumed..].trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(format!(
                "unexpected trailing characters after double-quoted YAML string at line {line_no}"
            )));
        }
        return Ok(Value::String(parsed));
    }

    if scalar.starts_with('\'') {
        let (parsed, consumed) = parse_single_quoted_prefix(scalar, line_no)?;
        if !scalar[consumed..].trim().is_empty() {
            return Err(OpenAiError::InvalidConfig(format!(
                "unexpected trailing characters after single-quoted YAML string at line {line_no}"
            )));
        }
        return Ok(Value::String(parsed));
    }

    if scalar.starts_with('[') {
        let inner = scalar
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .ok_or_else(|| {
                OpenAiError::InvalidConfig(format!(
                    "unclosed YAML flow sequence `[...]` at line {line_no}"
                ))
            })?;
        let parts = split_top_level_commas(inner, line_no)?;
        let mut items = Vec::with_capacity(parts.len());
        for part in parts {
            let pt = part.trim();
            if pt.is_empty() {
                continue;
            }
            items.push(parse_yaml_scalar_or_flow(pt, line_no)?);
        }
        return Ok(Value::Array(items));
    }

    if scalar.starts_with('{') {
        let inner = scalar
            .strip_prefix('{')
            .and_then(|rest| rest.strip_suffix('}'))
            .ok_or_else(|| {
                OpenAiError::InvalidConfig(format!(
                    "unclosed YAML flow mapping `{{...}}` at line {line_no}"
                ))
            })?;
        let parts = split_top_level_commas(inner, line_no)?;
        let mut obj = Map::new();
        for part in parts {
            let pt = part.trim();
            if pt.is_empty() {
                continue;
            }
            let Some((key, v_raw)) = split_yaml_mapping_line(pt, line_no)? else {
                return Err(OpenAiError::InvalidConfig(format!(
                    "invalid `key: value` inside YAML flow mapping at line {line_no}"
                )));
            };
            obj.insert(key, parse_yaml_scalar_or_flow(v_raw, line_no)?);
        }
        return Ok(Value::Object(obj));
    }

    // Numeric literals (avoiding leading-zero ambiguity like `0123`).
    let stripped_num = scalar.strip_prefix('-').unwrap_or(scalar);
    let has_leading_zero_ambiguity =
        stripped_num.len() > 1 && stripped_num.starts_with('0') && !stripped_num.starts_with("0.");
    if !has_leading_zero_ambiguity {
        if let Ok(unsigned) = scalar.parse::<u64>() {
            return Ok(Value::Number(Number::from(unsigned)));
        }
        if let Ok(i) = scalar.parse::<i64>() {
            return Ok(Value::Number(Number::from(i)));
        }
        if scalar.contains('.') {
            if let Ok(float) = scalar.parse::<f64>() {
                if let Some(num) = Number::from_f64(float) {
                    return Ok(Value::Number(num));
                }
            }
        }
    }

    Ok(Value::String(scalar.to_owned()))
}

#[expect(
    clippy::string_slice,
    reason = "`start` and `i` are adjacent to ASCII commas or the string ends, so they are char boundaries"
)]
fn split_top_level_commas(inner: &str, line_no: usize) -> Result<Vec<&str>, OpenAiError> {
    let bytes = inner.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;

    while let Some(&byte) = bytes.get(i) {
        if in_double {
            if byte == b'\\' {
                i += 2;
                continue;
            }
            if byte == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if byte == b'\'' {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
            i += 1;
            continue;
        }

        match byte {
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'[' | b'{' => depth += 1,
            b']' | b'}' => {
                if depth == 0 {
                    return Err(OpenAiError::InvalidConfig(format!(
                        "mismatched closing bracket in YAML flow collection at line {line_no}"
                    )));
                }
                depth -= 1;
            }
            b',' if depth == 0 => {
                parts.push(&inner[start..i]);
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }

    if in_double || in_single || depth != 0 {
        return Err(OpenAiError::InvalidConfig(format!(
            "unterminated quote or nested collection in YAML flow value at line {line_no}"
        )));
    }
    parts.push(&inner[start..]);
    Ok(parts)
}

fn parse_double_quoted_prefix(input: &str, line_no: usize) -> Result<(String, usize), OpenAiError> {
    let mut chars = input.char_indices();
    if chars.next().map(|(_, ch)| ch) != Some('"') {
        return Err(OpenAiError::InvalidConfig(format!(
            "expected opening double quote at line {line_no}"
        )));
    }
    let mut out = String::new();
    while let Some((idx, ch)) = chars.next() {
        if ch == '"' {
            return Ok((out, idx + 1));
        }
        if ch == '\\' {
            let Some((_, esc)) = chars.next() else {
                return Err(OpenAiError::InvalidConfig(format!(
                    "unterminated escape in double-quoted YAML string at line {line_no}"
                )));
            };
            match esc {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '0' => out.push('\0'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let Some((_, hc)) = chars.next() else {
                            return Err(OpenAiError::InvalidConfig(format!(
                                "incomplete \\uXXXX escape in YAML string at line {line_no}"
                            )));
                        };
                        hex.push(hc);
                    }
                    let code = u32::from_str_radix(&hex, 16).map_err(|_| {
                        OpenAiError::InvalidConfig(format!(
                            "invalid \\uXXXX hex escape in YAML string at line {line_no}"
                        ))
                    })?;
                    let decoded = char::from_u32(code).ok_or_else(|| {
                        OpenAiError::InvalidConfig(format!(
                            "invalid Unicode scalar in YAML string at line {line_no}"
                        ))
                    })?;
                    out.push(decoded);
                }
                other => {
                    out.push(other);
                }
            }
        } else {
            out.push(ch);
        }
    }
    Err(OpenAiError::InvalidConfig(format!(
        "unterminated double-quoted YAML string at line {line_no}"
    )))
}

fn parse_single_quoted_prefix(input: &str, line_no: usize) -> Result<(String, usize), OpenAiError> {
    if !input.starts_with('\'') {
        return Err(OpenAiError::InvalidConfig(format!(
            "expected opening single quote at line {line_no}"
        )));
    }
    let mut out = String::new();
    let mut i = 1usize;
    while let Some(ch) = input.get(i..).and_then(|rest| rest.chars().next()) {
        let ch_len = ch.len_utf8();
        if ch == '\'' {
            if input.as_bytes().get(i + 1) == Some(&b'\'') {
                out.push('\'');
                i += 2;
                continue;
            }
            return Ok((out, i + 1));
        }
        out.push(ch);
        i += ch_len;
    }
    Err(OpenAiError::InvalidConfig(format!(
        "unterminated single-quoted YAML string at line {line_no}"
    )))
}
