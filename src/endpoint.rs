//! `OpenAI` API selection and endpoint URL resolution.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::config::DEFAULT_CODEX_RESPONSES_ENDPOINT;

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

impl fmt::Display for OpenAiApiKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Responses => f.write_str("openai-responses"),
            Self::ChatCompletions => f.write_str("openai-completions"),
            Self::CodexResponses => f.write_str("openai-codex-responses"),
        }
    }
}

/// Resolve a base URL or full endpoint into the canonical `/v1/chat/completions` URL:
/// - If `base_url` ends with `/v1/chat/completions` (or `/chat/completions`), use as-is.
/// - If `base_url` ends with `/v1` (e.g. `https://llm.example.com/v1`), append `/chat/completions`.
/// - Otherwise append `/v1/chat/completions`.
pub fn resolve_chat_completions_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/v1/chat/completions") || trimmed.ends_with("/chat/completions") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/chat/completions")
    } else {
        format!("{trimmed}/v1/chat/completions")
    }
}

/// Resolve a base URL or full endpoint into the canonical `/v1/responses` URL.
pub fn resolve_responses_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with("/responses") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/v1") {
        format!("{trimmed}/responses")
    } else {
        format!("{trimmed}/v1/responses")
    }
}

/// Resolve a base URL or full endpoint into the canonical `OpenAI` Codex `/codex/responses` URL:
/// - Empty/whitespace resolves to [`DEFAULT_CODEX_RESPONSES_ENDPOINT`].
/// - If `base_url` ends with `/codex/responses`, use as-is.
/// - If `base_url` ends with `/codex`, append `/responses`.
/// - Otherwise append `/codex/responses`.
pub fn resolve_codex_responses_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return DEFAULT_CODEX_RESPONSES_ENDPOINT.to_owned();
    }
    if trimmed.ends_with("/codex/responses") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/codex") {
        format!("{trimmed}/responses")
    } else {
        format!("{trimmed}/codex/responses")
    }
}

/// Resolve a base URL or Codex Responses endpoint into the canonical `/responses/compact` URL:
/// - Empty/whitespace resolves to [`DEFAULT_CODEX_COMPACT_ENDPOINT`].
/// - If `base_url` ends with `/responses/compact`, use as-is.
/// - If `base_url` ends with `/responses`, append `/compact`.
/// - If `base_url` ends with `/codex`, append `/responses/compact`.
/// - Otherwise append `/codex/responses/compact`.
pub fn resolve_codex_compact_endpoint(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return DEFAULT_CODEX_COMPACT_ENDPOINT.to_owned();
    }
    if trimmed.ends_with("/responses/compact") {
        trimmed.to_owned()
    } else if trimmed.ends_with("/responses") {
        format!("{trimmed}/compact")
    } else if trimmed.ends_with("/codex") {
        format!("{trimmed}/responses/compact")
    } else {
        format!("{trimmed}/codex/responses/compact")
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
