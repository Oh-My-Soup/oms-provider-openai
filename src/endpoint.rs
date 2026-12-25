//! `OpenAI` API selection and endpoint URL resolution.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{config::DEFAULT_CODEX_RESPONSES_ENDPOINT, error::OpenAiError};

/// Default base URL for the official `OpenAI` Codex (`ChatGPT` `OAuth`) backend.
pub const DEFAULT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api";

/// Default `OpenAI` Codex remote compaction endpoint URL.
pub const DEFAULT_CODEX_COMPACT_ENDPOINT: &str =
    "https://chatgpt.com/backend-api/codex/responses/compact";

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
        let (path, _query) = split_query(trimmed);
        if path.is_empty() {
            return None;
        }
        if path.ends_with("/codex/responses")
            || path.ends_with("/codex")
            || is_official_codex_endpoint(trimmed)
        {
            Some(Self::CodexResponses)
        } else if path.ends_with("/chat/completions") {
            Some(Self::ChatCompletions)
        } else if path.ends_with("/responses") {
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
            // The value is not shown, because it can be a key that was pasted into the wrong field.
            _ => Err(OpenAiError::InvalidConfig(
                "unsupported OpenAI API kind; expected `openai-completions`, `openai-responses`, or `openai-codex-responses`"
                    .to_owned(),
            )),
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

/// Split a URL before its query or fragment. Endpoint paths are read from the first part, without
/// slashes at its end, and added to it.
fn split_query(url: &str) -> (&str, &str) {
    let url = url.trim();
    let query_start = url.find(['?', '#']).unwrap_or(url.len());
    let (path, query) = url.split_at_checked(query_start).unwrap_or((url, ""));
    (path.trim_end_matches('/'), query)
}

/// Resolve a base URL or full endpoint into the canonical `/v1/chat/completions` URL:
/// - If `base_url` ends with `/v1/chat/completions` (or `/chat/completions`), use as-is.
/// - If `base_url` ends with `/v1` (e.g. `https://llm.example.com/v1`), append `/chat/completions`.
/// - Otherwise append `/v1/chat/completions`.
///
/// A query stays behind the path, here and in the other resolvers.
pub fn resolve_chat_completions_endpoint(base_url: &str) -> String {
    let (path, query) = split_query(base_url);
    if path.is_empty() {
        return String::new();
    }
    if path.ends_with("/chat/completions") {
        format!("{path}{query}")
    } else if path.ends_with("/v1") {
        format!("{path}/chat/completions{query}")
    } else {
        format!("{path}/v1/chat/completions{query}")
    }
}

/// Resolve a base URL or full endpoint into the canonical `/v1/responses` URL.
pub fn resolve_responses_endpoint(base_url: &str) -> String {
    let (path, query) = split_query(base_url);
    if path.is_empty() {
        return String::new();
    }
    if path.ends_with("/responses") {
        format!("{path}{query}")
    } else if path.ends_with("/v1") {
        format!("{path}/responses{query}")
    } else {
        format!("{path}/v1/responses{query}")
    }
}

/// Resolve a base URL or full endpoint into the canonical `OpenAI` Codex `/codex/responses` URL:
/// - Empty/whitespace resolves to [`DEFAULT_CODEX_RESPONSES_ENDPOINT`].
/// - If `base_url` ends with `/codex/responses`, use as-is.
/// - If `base_url` ends with `/codex`, append `/responses`.
/// - Otherwise append `/codex/responses`.
pub fn resolve_codex_responses_endpoint(base_url: &str) -> String {
    let (path, query) = split_query(base_url);
    if path.is_empty() {
        return DEFAULT_CODEX_RESPONSES_ENDPOINT.to_owned();
    }
    if path.ends_with("/codex/responses") {
        format!("{path}{query}")
    } else if path.ends_with("/codex") {
        format!("{path}/responses{query}")
    } else {
        format!("{path}/codex/responses{query}")
    }
}

/// Resolve a base URL or Codex Responses endpoint into the canonical `/responses/compact` URL:
/// - Empty/whitespace resolves to [`DEFAULT_CODEX_COMPACT_ENDPOINT`].
/// - If `base_url` ends with `/responses/compact`, use as-is.
/// - If `base_url` ends with `/responses`, append `/compact`.
/// - If `base_url` ends with `/codex`, append `/responses/compact`.
/// - Otherwise append `/codex/responses/compact`.
pub fn resolve_codex_compact_endpoint(base_url: &str) -> String {
    let (path, query) = split_query(base_url);
    if path.is_empty() {
        return DEFAULT_CODEX_COMPACT_ENDPOINT.to_owned();
    }
    if path.ends_with("/responses/compact") {
        format!("{path}{query}")
    } else if path.ends_with("/responses") {
        format!("{path}/compact{query}")
    } else if path.ends_with("/codex") {
        format!("{path}/responses/compact{query}")
    } else {
        format!("{path}/codex/responses/compact{query}")
    }
}

fn contains_encoded_path_traversal(path: &str) -> bool {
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
