//! `OpenAI` API selection and endpoint URL resolution.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{config::DEFAULT_CODEX_RESPONSES_ENDPOINT, error::OpenAiError};

/// Default `OpenAI` Responses remote compaction endpoint URL.
pub const DEFAULT_OPENAI_RESPONSES_COMPACT_ENDPOINT: &str =
    "https://api.openai.com/v1/responses/compact";

/// Default base URL for the official `OpenAI` Codex (`ChatGPT` `OAuth`) backend.
pub const DEFAULT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api";

/// Default `OpenAI` Codex remote compaction endpoint URL.
pub const DEFAULT_CODEX_COMPACT_ENDPOINT: &str =
    "https://chatgpt.com/backend-api/codex/responses/compact";

/// Default `OpenAI` Codex (`ChatGPT` `OAuth`) usage/quota endpoint URL.
pub const DEFAULT_CODEX_USAGE_ENDPOINT: &str = "https://chatgpt.com/backend-api/wham/usage";

/// Default `OpenAI` Codex saved rate-limit reset credits listing endpoint URL.
pub const DEFAULT_CODEX_RESET_CREDITS_ENDPOINT: &str =
    "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits";

/// Default `OpenAI` Codex saved rate-limit reset credit consumption endpoint URL.
pub const DEFAULT_CODEX_RESET_CREDITS_CONSUME_ENDPOINT: &str =
    "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits/consume";

/// Discriminator selecting between `OpenAI` `/v1/responses`, `/v1/chat/completions`,
/// and `OpenAI` Codex `/codex/responses`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiKind {
    Responses,
    ChatCompletions,
    CodexResponses,
}

impl OpenAiApiKind {
    /// Infer the `OpenAI` API dialect named by `url`, returning `None` when `url` is only a
    /// generic base URL so callers can apply their own default dialect.
    pub fn from_endpoint(url: &str) -> Option<Self> {
        let trimmed = url.trim().trim_end_matches('/');
        if trimmed.is_empty() {
            return None;
        }
        if trimmed.ends_with("/codex/responses")
            || trimmed.ends_with("/codex")
            || is_official_codex_endpoint(trimmed)
        {
            Some(Self::CodexResponses)
        } else if trimmed.ends_with("/chat/completions") {
            Some(Self::ChatCompletions)
        } else if trimmed.ends_with("/responses") {
            Some(Self::Responses)
        } else {
            None
        }
    }

    /// Resolve `base_url` into the canonical endpoint URL for this `OpenAI` API dialect.
    pub fn resolve_endpoint(self, base_url: &str) -> String {
        match self {
            Self::Responses => resolve_responses_endpoint(base_url),
            Self::ChatCompletions => resolve_chat_completions_endpoint(base_url),
            Self::CodexResponses => resolve_codex_responses_endpoint(base_url),
        }
    }
}

impl FromStr for OpenAiApiKind {
    type Err = OpenAiError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai-responses" | "responses" => Ok(Self::Responses),
            "openai-completions" | "openai-chat-completions" | "chat-completions" => {
                Ok(Self::ChatCompletions)
            }
            "openai-codex-responses" | "codex-responses" => Ok(Self::CodexResponses),
            _ => Err(OpenAiError::InvalidConfig(format!(
                "unsupported OpenAI API kind `{raw}`; expected `openai-completions`, `openai-responses`, or `openai-codex-responses`"
            ))),
        }
    }
}

impl fmt::Display for OpenAiApiKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Responses => f.write_str("openai-responses"),
            Self::ChatCompletions => f.write_str("openai-completions"),
            Self::CodexResponses => f.write_str("openai-codex-responses"),
        }
    }
}

/// Split `raw` into `(origin, path)` where `origin` is `scheme://authority` when `://` is
/// present and `path` is the path component with trailing `/` stripped.
///
/// Suffix matching and stripping operate strictly on `path` so a hostname such as `codex`,
/// `wham`, `responses`, or `v1` can never match a leading `/` across the `://` delimiter.
fn split_origin_and_trimmed_path(raw: &str) -> (&str, &str) {
    let trimmed = raw.trim();
    let Some(scheme_end) = trimmed.find("://") else {
        return ("", trimmed.trim_end_matches('/'));
    };
    let after_scheme = scheme_end.saturating_add(3);
    let remainder = trimmed.get(after_scheme..).unwrap_or_default();
    match remainder.find(['/', '?', '#']) {
        Some(offset) if remainder.as_bytes().get(offset) == Some(&b'/') => {
            let split_idx = after_scheme.saturating_add(offset);
            (
                trimmed.get(..split_idx).unwrap_or(trimmed),
                trimmed
                    .get(split_idx..)
                    .unwrap_or_default()
                    .trim_end_matches('/'),
            )
        }
        _ => (trimmed, ""),
    }
}

/// Split `raw` into `(origin, trimmed_path, query_suffix)` where `origin` is `scheme://authority`
/// when `://` is present, `trimmed_path` is the path component with trailing `/` stripped, and
/// `query_suffix` is the optional `?query` (and trailing fragment) preserved verbatim.
///
/// Returns `None` when the non-query portion of `raw` is empty or consists solely of `/`.
fn split_origin_path_and_query(raw: &str) -> Option<(&str, &str, Option<&str>)> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (raw_base, query_part) = match trimmed.split_once('?') {
        Some((base, query)) => (base, Some(query)),
        None => (trimmed, None),
    };
    if raw_base.trim().trim_end_matches('/').is_empty() {
        return None;
    }
    let (origin, path) = split_origin_and_trimmed_path(raw_base);
    Some((origin, path, query_part))
}

fn append_query(resolved: String, query_part: Option<&str>) -> String {
    match query_part {
        Some(query) => format!("{resolved}?{query}"),
        None => resolved,
    }
}

/// Resolve a base URL or full endpoint into the canonical `/v1/chat/completions` URL:
/// - Preserves any `?query` suffix (for example `api-version`).
/// - If the path ends with `/v1/chat/completions` (or `/chat/completions`), use as-is.
/// - If the path ends with `/v1` (e.g. `https://llm.example.com/v1`), append `/chat/completions`.
/// - Otherwise append `/v1/chat/completions`.
pub fn resolve_chat_completions_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return String::new();
    };
    let resolved = if path.ends_with("/v1/chat/completions") || path.ends_with("/chat/completions")
    {
        format!("{origin}{path}")
    } else if path.ends_with("/v1") {
        format!("{origin}{path}/chat/completions")
    } else {
        format!("{origin}{path}/v1/chat/completions")
    };
    append_query(resolved, query_part)
}

/// Resolve a base URL or full endpoint into the canonical `/v1/responses` URL, preserving any
/// `?query` suffix.
pub fn resolve_responses_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return String::new();
    };
    let resolved = if path.ends_with("/responses") {
        format!("{origin}{path}")
    } else if path.ends_with("/v1") {
        format!("{origin}{path}/responses")
    } else {
        format!("{origin}{path}/v1/responses")
    };
    append_query(resolved, query_part)
}

/// Resolve a base URL or Responses endpoint into the canonical `/v1/responses/compact` URL:
/// - Empty/whitespace returns an empty string (failing closed on config validation).
/// - Preserves any `?query` suffix (for example `api-version`).
/// - If the path ends with `/responses/compact`, use as-is.
/// - If the path ends with `/responses`, append `/compact`.
/// - If the path ends with `/v1`, append `/responses/compact`.
/// - Otherwise append `/v1/responses/compact`.
pub fn resolve_responses_compact_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return String::new();
    };
    let resolved_path = if path.ends_with("/responses/compact") {
        format!("{origin}{path}")
    } else if path.ends_with("/responses") {
        format!("{origin}{path}/compact")
    } else if path.ends_with("/v1") {
        format!("{origin}{path}/responses/compact")
    } else {
        format!("{origin}{path}/v1/responses/compact")
    };
    append_query(resolved_path, query_part)
}

/// Normalize a `ChatGPT` account-API base URL (`wham/usage`, `wham/rate-limit-reset-credits`)
/// to the canonical `${origin}/backend-api` origin when pointing at `chatgpt.com` or
/// `chat.openai.com`, falling back to [`DEFAULT_CODEX_BASE_URL`] for empty values or non-canonical
/// proxy hosts so account quota probes never leak credentials to third-party streaming proxies.
pub fn normalize_canonical_codex_usage_base_url(base_url: Option<&str>) -> String {
    let Some(raw) = base_url else {
        return DEFAULT_CODEX_BASE_URL.to_owned();
    };
    if raw.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return DEFAULT_CODEX_BASE_URL.to_owned();
    }
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.bytes().any(|byte| byte <= 0x20 || byte == 0x7F)
        || trimmed.contains('\\')
    {
        return DEFAULT_CODEX_BASE_URL.to_owned();
    }
    let Some(without_scheme) = trimmed.strip_prefix("https://") else {
        return DEFAULT_CODEX_BASE_URL.to_owned();
    };
    let authority = match without_scheme.find(['/', '?', '#']) {
        Some(idx) => without_scheme.get(..idx).unwrap_or_default(),
        None => without_scheme,
    };
    if authority.contains('@') {
        return DEFAULT_CODEX_BASE_URL.to_owned();
    }
    if authority.eq_ignore_ascii_case("chatgpt.com")
        || authority.eq_ignore_ascii_case("chatgpt.com:443")
    {
        return "https://chatgpt.com/backend-api".to_owned();
    }
    if authority.eq_ignore_ascii_case("chat.openai.com")
        || authority.eq_ignore_ascii_case("chat.openai.com:443")
    {
        return "https://chat.openai.com/backend-api".to_owned();
    }
    DEFAULT_CODEX_BASE_URL.to_owned()
}

fn strip_codex_endpoint_suffix(path: &str) -> &str {
    let trimmed = path.trim_end_matches('/');
    trimmed
        .strip_suffix("/codex/responses/compact")
        .or_else(|| trimmed.strip_suffix("/codex/responses"))
        .or_else(|| trimmed.strip_suffix("/codex"))
        .or_else(|| trimmed.strip_suffix("/wham/rate-limit-reset-credits/consume"))
        .or_else(|| trimmed.strip_suffix("/wham/rate-limit-reset-credits"))
        .or_else(|| trimmed.strip_suffix("/wham/usage"))
        .or_else(|| trimmed.strip_suffix("/wham"))
        .unwrap_or(trimmed)
}

/// Resolve a Codex account-API base URL into the `/wham/usage` endpoint URL.
///
/// Empty inputs default to [`DEFAULT_CODEX_USAGE_ENDPOINT`]. Trailing Codex streaming paths
/// (`/codex/responses`, `/codex`) and sibling `/wham/*` paths are stripped cleanly from the URL
/// path component before appending `/wham/usage`, preserving any `?query` suffix.
pub fn resolve_codex_usage_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return DEFAULT_CODEX_USAGE_ENDPOINT.to_owned();
    };
    let resolved = if path.ends_with("/wham/usage") {
        format!("{origin}{path}")
    } else {
        let root = strip_codex_endpoint_suffix(path);
        format!("{origin}{root}/wham/usage")
    };
    append_query(resolved, query_part)
}

/// Resolve a Codex account-API base URL into the `/wham/rate-limit-reset-credits` listing URL,
/// preserving any `?query` suffix.
pub fn resolve_codex_reset_credits_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return DEFAULT_CODEX_RESET_CREDITS_ENDPOINT.to_owned();
    };
    let resolved = if path.ends_with("/wham/rate-limit-reset-credits") {
        format!("{origin}{path}")
    } else {
        let root = strip_codex_endpoint_suffix(path);
        format!("{origin}{root}/wham/rate-limit-reset-credits")
    };
    append_query(resolved, query_part)
}

/// Resolve a Codex account-API base URL into the `/wham/rate-limit-reset-credits/consume` URL,
/// preserving any `?query` suffix.
pub fn resolve_codex_reset_credits_consume_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return DEFAULT_CODEX_RESET_CREDITS_CONSUME_ENDPOINT.to_owned();
    };
    let resolved = if path.ends_with("/wham/rate-limit-reset-credits/consume") {
        format!("{origin}{path}")
    } else {
        let root = strip_codex_endpoint_suffix(path);
        format!("{origin}{root}/wham/rate-limit-reset-credits/consume")
    };
    append_query(resolved, query_part)
}

/// Resolve a base URL or full endpoint into the canonical `OpenAI` Codex `/codex/responses` URL:
/// - Empty/whitespace resolves to [`DEFAULT_CODEX_RESPONSES_ENDPOINT`].
/// - Preserves any `?query` suffix.
/// - If the path ends with `/codex/responses/compact`, strip `/compact`.
/// - If the path ends with `/codex/responses`, use as-is.
/// - If the path ends with `/codex`, append `/responses`.
/// - Otherwise append `/codex/responses`.
pub fn resolve_codex_responses_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return DEFAULT_CODEX_RESPONSES_ENDPOINT.to_owned();
    };
    let resolved = if let Some(root) = path.strip_suffix("/codex/responses/compact") {
        format!("{origin}{root}/codex/responses")
    } else if path.ends_with("/codex/responses") {
        format!("{origin}{path}")
    } else if path.ends_with("/codex") {
        format!("{origin}{path}/responses")
    } else {
        format!("{origin}{path}/codex/responses")
    };
    append_query(resolved, query_part)
}

/// Resolve a base URL or Codex Responses endpoint into the canonical `/responses/compact` URL:
/// - Empty/whitespace resolves to [`DEFAULT_CODEX_COMPACT_ENDPOINT`].
/// - Preserves any `?query` suffix.
/// - If the path ends with `/responses/compact`, use as-is.
/// - If the path ends with `/responses`, append `/compact`.
/// - If the path ends with `/codex`, append `/responses/compact`.
/// - Otherwise append `/codex/responses/compact`.
pub fn resolve_codex_compact_endpoint(base_url: &str) -> String {
    let Some((origin, path, query_part)) = split_origin_path_and_query(base_url) else {
        return DEFAULT_CODEX_COMPACT_ENDPOINT.to_owned();
    };
    let resolved = if path.ends_with("/responses/compact") {
        format!("{origin}{path}")
    } else if path.ends_with("/responses") {
        format!("{origin}{path}/compact")
    } else if path.ends_with("/codex") {
        format!("{origin}{path}/responses/compact")
    } else {
        format!("{origin}{path}/codex/responses/compact")
    };
    append_query(resolved, query_part)
}

pub(crate) fn contains_encoded_path_traversal(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains("%2e") || lower.contains("%2f") || lower.contains("%5c")
}

/// Strict check that `url` targets the official `OpenAI` Codex backend origin and path boundary
/// (`https://chatgpt.com/backend-api` or a sub-path underneath it).
///
/// Rejects look-alike hostnames (`https://chatgpt.com.evil.example/backend-api`), sibling paths
/// (`https://chatgpt.com/backend-api-evil`), path traversal segments (`..`), percent-encoded
/// traversal sequences (`%2e`, `%2f`, `%5c`), backslashes (`\`), interior whitespace, and ASCII
/// control characters (`< 0x20` or `0x7F`).
pub fn is_official_codex_endpoint(url: &str) -> bool {
    if url.bytes().any(|byte| byte < 0x20 || byte == 0x7F) {
        return false;
    }
    let trimmed = url.trim();
    if trimmed.bytes().any(|byte| byte <= 0x20 || byte == 0x7F) || trimmed.contains('\\') {
        return false;
    }
    let Some(without_scheme) = trimmed.strip_prefix("https://") else {
        return false;
    };
    let (authority, path_and_more) = match without_scheme.find(['/', '?', '#']) {
        Some(idx) => (
            without_scheme.get(..idx).unwrap_or_default(),
            without_scheme.get(idx..).unwrap_or_default(),
        ),
        None => (without_scheme, ""),
    };
    if !authority.eq_ignore_ascii_case("chatgpt.com")
        && !authority.eq_ignore_ascii_case("chatgpt.com:443")
    {
        return false;
    }
    let raw_path = path_and_more.split(['?', '#']).next().unwrap_or_default();
    if contains_encoded_path_traversal(raw_path)
        || raw_path.split('/').any(|segment| segment == "..")
    {
        return false;
    }
    raw_path == "/backend-api" || raw_path.starts_with("/backend-api/")
}
