//! `OpenAI` API selection and endpoint URL resolution.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Discriminator selecting between `OpenAI` `/v1/responses` and `/v1/chat/completions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OpenAiApiKind {
    Responses,
    ChatCompletions,
}

impl fmt::Display for OpenAiApiKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Responses => f.write_str("openai-responses"),
            Self::ChatCompletions => f.write_str("openai-completions"),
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
