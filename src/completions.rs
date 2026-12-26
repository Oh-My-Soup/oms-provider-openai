//! Pure-Rust `OpenAI` Chat Completions (`/v1/chat/completions`, `api: openai-completions`)
//! provider, compatibility dialect encoder and response parser (RFC-0001 §4.3, §4.4 Slot 1,
//! R9–R11, R19, B4, B5).

mod config;
mod provider;
mod request;
mod response;

pub use oms_provider_support::{
    ThinkSplitChunk, ThinkTagStreamSplitter, ThinkingCallback, strip_leading_think_tags,
};

pub use self::{
    config::{
        ChatCompletionsCompat, CompatOptions, DEFAULT_CHAT_COMPAT_CLASS, DEFAULT_CHAT_ENCODING_REV,
        DEFAULT_OPENAI_CHAT_COMPLETIONS_ENDPOINT, MaxTokensField,
        OPENAI_CHAT_COMPLETIONS_API_FAMILY, OpenAiChatCompletionsConfig,
    },
    provider::OpenAiChatCompletionsProvider,
    request::{
        EncodedChatCompletionsRequest, compute_chat_projection_digest, effective_chat_model,
        encode_chat_completions_request, encode_chat_completions_request_with_options,
        encode_chat_tool_descriptor,
    },
    response::{
        ChatCompletionsReplayPayload, parse_chat_completions_body,
        parse_chat_completions_body_with_callback, parse_chat_completions_body_with_guard,
        parse_chat_completions_stream, parse_chat_completions_stream_with_callback,
        parse_chat_completions_stream_with_guard,
    },
};
