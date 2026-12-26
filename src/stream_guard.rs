//! Streaming output guard integrating [`StreamMarkupHealer`], [`ThinkingLoopDetector`],
//! `DSML` tool-argument leak stripping, and Harmony leak detection (`oms-provider-support`,
//! `CS-34`, `CS-35`, `CS-37`).

use oms_contracts::LogicalCallId;
use oms_provider_support::{
    HarmonySurface, StreamHealChunk, StreamHealConfig, StreamMarkupHealer, ThinkingLoopConfig,
    ThinkingLoopDetector, detect_harmony_leak, scrub_error_label, strip_dsml_argument_leak,
};
use serde_json::{Value, json};

use crate::error::OpenAiError;

/// Maximum JSON object/array nesting depth traversed when healing `DSML` argument leaks (`CS-37`).
const MAX_JSON_HEAL_DEPTH: usize = 64;

/// Configuration for streaming markup healing and degenerate thinking-loop detection on `OpenAI`
/// Responses, Codex, and Chat Completions streams.
///
/// Everything that can change, cut or reject valid model output is off by default, because an
/// answer may be about these markers. Callers enable it for model families that leak them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamGuardConfig {
    /// Optional [`StreamHealConfig`] controlling [`StreamMarkupHealer`] on visible text deltas
    /// (`None` by default).
    pub stream_heal: Option<StreamHealConfig>,
    /// Optional [`ThinkingLoopConfig`] controlling [`ThinkingLoopDetector`] on native and healed
    /// reasoning deltas (`None` by default).
    pub thinking_loop: Option<ThinkingLoopConfig>,
    /// Strip trailing leaked `DSML` markup from string tool-call argument values (`false` by
    /// default).
    pub heal_dsml_tool_arguments: bool,
    /// Report a Harmony protocol leak after the parsed `JSON` end of raw tool-call arguments as
    /// such (`true` by default). These arguments are not valid `JSON` and fail either way.
    pub reject_harmony_tool_arg_leak: bool,
    /// Detect and fail closed on residual unhealed Harmony protocol markers in finalized visible
    /// assistant text (for example `commentary to=functions.<tool>` cascades outside code;
    /// `false` by default).
    pub reject_unhealed_harmony_leak: bool,
}

impl Default for StreamGuardConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamGuardConfig {
    /// Default guard, which passes all valid model output through unchanged.
    pub const fn new() -> Self {
        Self {
            stream_heal: None,
            thinking_loop: None,
            heal_dsml_tool_arguments: false,
            reject_harmony_tool_arg_leak: true,
            reject_unhealed_harmony_leak: false,
        }
    }

    /// Construct a completely disabled guard (raw pass-through for callers opting out).
    pub const fn disabled() -> Self {
        Self {
            stream_heal: None,
            thinking_loop: None,
            heal_dsml_tool_arguments: false,
            reject_harmony_tool_arg_leak: false,
            reject_unhealed_harmony_leak: false,
        }
    }

    /// Set or disable [`StreamHealConfig`].
    pub const fn with_stream_heal(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_heal = config;
        self
    }

    /// Set or disable [`ThinkingLoopConfig`].
    pub const fn with_thinking_loop(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.thinking_loop = config;
        self
    }

    /// Enable or disable `DSML` tail stripping on parsed tool-call string arguments.
    pub const fn with_heal_dsml_tool_arguments(mut self, enabled: bool) -> Self {
        self.heal_dsml_tool_arguments = enabled;
        self
    }

    /// Enable or disable failing closed on trailing Harmony leaks in raw tool-call arguments.
    pub const fn with_reject_harmony_tool_arg_leak(mut self, enabled: bool) -> Self {
        self.reject_harmony_tool_arg_leak = enabled;
        self
    }

    /// Enable or disable failing closed on unhealed Harmony leak signals in visible text.
    pub const fn with_reject_unhealed_harmony_leak(mut self, enabled: bool) -> Self {
        self.reject_unhealed_harmony_leak = enabled;
        self
    }
}

/// Stateful per-stream runtime applying [`StreamMarkupHealer`] and [`ThinkingLoopDetector`].
#[derive(Debug)]
pub(crate) struct StreamGuard {
    config: StreamGuardConfig,
    healer: Option<StreamMarkupHealer>,
    loop_detector: Option<ThinkingLoopDetector>,
}

impl Default for StreamGuard {
    fn default() -> Self {
        Self::new(StreamGuardConfig::default())
    }
}

impl StreamGuard {
    pub(crate) fn new(config: StreamGuardConfig) -> Self {
        Self {
            healer: config.stream_heal.map(StreamMarkupHealer::with_config),
            loop_detector: config.thinking_loop.map(ThinkingLoopDetector::new),
            config,
        }
    }

    /// Feed a streamed visible text delta through [`StreamMarkupHealer`] and validate any healed
    /// thinking output against [`ThinkingLoopDetector`].
    pub(crate) fn push_text(&mut self, delta: &str) -> Result<StreamHealChunk, OpenAiError> {
        if delta.is_empty() {
            return Ok(StreamHealChunk::default());
        }
        let chunk = match self.healer.as_mut() {
            Some(healer) => healer.push(delta),
            None => StreamHealChunk {
                text_delta: delta.to_owned(),
                ..StreamHealChunk::default()
            },
        };
        if !chunk.thinking_delta.is_empty() {
            self.push_reasoning(&chunk.thinking_delta)?;
        }
        Ok(chunk)
    }

    /// Flush held-back bytes in [`StreamMarkupHealer`] and reset its per-item parser state at a
    /// clean text-item or stream boundary so unclosed code fences, inline backticks, line
    /// indentation, or escape flags cannot bleed across items.
    pub(crate) fn flush_text(&mut self) -> Result<StreamHealChunk, OpenAiError> {
        let Some(healer) = self.healer.as_mut() else {
            return Ok(StreamHealChunk::default());
        };
        let chunk = healer.flush();
        healer.reset();
        if !chunk.thinking_delta.is_empty() {
            self.push_reasoning(&chunk.thinking_delta)?;
        }
        Ok(chunk)
    }

    /// Heal a complete unstreamed text block (for example from a non-streaming `JSON` response or
    /// `response.output_text.done` with no prior deltas) and scan any extracted thinking for loops.
    pub(crate) fn heal_one_shot_text(
        &mut self,
        text: &str,
    ) -> Result<StreamHealChunk, OpenAiError> {
        if text.is_empty() {
            return Ok(StreamHealChunk::default());
        }
        let chunk = match self.config.stream_heal {
            Some(heal_cfg) => {
                let mut local = StreamMarkupHealer::with_config(heal_cfg);
                let mut out = local.push(text);
                let tail = local.flush();
                out.thinking_delta.push_str(&tail.thinking_delta);
                out.text_delta.push_str(&tail.text_delta);
                out.stripped_tokens = out.stripped_tokens.saturating_add(tail.stripped_tokens);
                out.saw_stray_thinking_close |= tail.saw_stray_thinking_close;
                out
            }
            None => StreamHealChunk {
                text_delta: text.to_owned(),
                ..StreamHealChunk::default()
            },
        };
        if !chunk.thinking_delta.is_empty() {
            self.push_reasoning(&chunk.thinking_delta)?;
        }
        Ok(chunk)
    }

    /// Feed a native or healed reasoning delta into [`ThinkingLoopDetector`], failing closed on
    /// degenerate loops.
    pub(crate) fn push_reasoning(&mut self, delta: &str) -> Result<(), OpenAiError> {
        if delta.is_empty() {
            return Ok(());
        }
        if let Some(detector) = self.loop_detector.as_mut() {
            if let Some(detection) = detector.push(delta) {
                return Err(OpenAiError::ThinkingLoopDetected {
                    detection,
                    kind: detector.detection_kind(),
                });
            }
        }
        Ok(())
    }

    /// Run final EOF scan on [`ThinkingLoopDetector`] when a stream terminates cleanly.
    pub(crate) fn finish_reasoning(&mut self) -> Result<(), OpenAiError> {
        if let Some(detector) = self.loop_detector.as_mut() {
            if let Some(detection) = detector.flush() {
                return Err(OpenAiError::ThinkingLoopDetected {
                    detection,
                    kind: detector.detection_kind(),
                });
            }
        }
        Ok(())
    }

    /// Check finalized visible assistant text for residual unhealed Harmony protocol leaks.
    pub(crate) fn check_visible_text(&self, text: &str) -> Result<(), OpenAiError> {
        if !self.config.reject_unhealed_harmony_leak || text.is_empty() {
            return Ok(());
        }
        if let Some(detection) = detect_harmony_leak(text, HarmonySurface::AssistantText, None) {
            return Err(OpenAiError::HarmonyLeakDetected(detection));
        }
        Ok(())
    }

    /// Parse raw `JSON` tool-call arguments, healing trailing `DSML` parameter leaks when
    /// configured and failing closed with [`OpenAiError::HarmonyLeakDetected`] if a Harmony leak
    /// trails past a parsed `JSON` argument object.
    pub(crate) fn parse_and_heal_tool_arguments(
        &self,
        raw_args: &str,
        tool_name: &str,
        logical_call_id: LogicalCallId,
    ) -> Result<Value, OpenAiError> {
        let trimmed = raw_args.trim();
        if trimmed.is_empty() {
            return Ok(json!({}));
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(mut value) => {
                if self.config.heal_dsml_tool_arguments {
                    heal_dsml_in_json_value(&mut value, 0);
                }
                Ok(value)
            }
            Err(json_error) => {
                if self.config.reject_harmony_tool_arg_leak {
                    if let Some(parsed_end) = parsed_json_prefix_end(trimmed) {
                        if let Some(detection) =
                            detect_harmony_leak(trimmed, HarmonySurface::ToolArg, Some(parsed_end))
                        {
                            return Err(OpenAiError::HarmonyLeakDetected(detection));
                        }
                    }
                }
                Err(OpenAiError::MalformedResponse(format!(
                    "invalid JSON arguments for tool `{}` ({logical_call_id}): {json_error}",
                    scrub_error_label(tool_name)
                )))
            }
        }
    }
}

fn parsed_json_prefix_end(raw: &str) -> Option<usize> {
    let mut stream = serde_json::Deserializer::from_str(raw).into_iter::<Value>();
    if matches!(stream.next(), Some(Ok(_))) {
        let offset = stream.byte_offset();
        if offset > 0 && offset < raw.len() {
            return Some(offset);
        }
    }
    None
}

fn heal_dsml_in_json_value(value: &mut Value, depth: usize) {
    if depth >= MAX_JSON_HEAL_DEPTH {
        return;
    }
    match value {
        Value::String(text) => {
            if let Some(cleaned) = strip_dsml_argument_leak(text) {
                *text = cleaned.to_owned();
            }
        }
        Value::Array(items) => {
            for item in items {
                heal_dsml_in_json_value(item, depth.saturating_add(1));
            }
        }
        Value::Object(map) => {
            for entry in map.values_mut() {
                heal_dsml_in_json_value(entry, depth.saturating_add(1));
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}
